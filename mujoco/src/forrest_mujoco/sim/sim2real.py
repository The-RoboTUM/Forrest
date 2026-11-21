"""Per-robot physical parameters drawn from the distributions in a profile's ``sim2real.yaml``.

Used by: `rl/env.py` when `EnvCfg.sim2real` is on, at start-up and (by default) at every episode reset.
How: parses each entry into a distribution and writes one draw per robot into `WarpSim`'s per-world arrays.

Each value in the file is a number (fixed), ``{mean, std, min, max}`` (normal, clipped; ``std``, ``min`` and ``max``
optional) or ``{uniform: [lo, hi]}``. ``mean`` and ``std`` may be lists for vector parameters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from forrest_mujoco.sim.motors import MOTOR_TYPES
from forrest_mujoco.sim.tendon_switch import SIDES, SWITCHED

if TYPE_CHECKING:
    from forrest_mujoco.sim.warp_sim import WarpSim

TENDONS = ("gst", "dft", "kft", "edt1", "edt2")
SENSOR_KEYS = (
    "lin_vel_noise",
    "lin_vel_bias",
    "ang_vel_noise",
    "gravity_noise",
    "joint_pos_noise",
    "joint_vel_noise",
    "contact_flip_prob",
    "obs_delay_steps",
    "action_delay_steps",
)
SCHEMA = {
    "motors": (*MOTOR_TYPES, "kp_scale", "kd_scale"),
    "joints": ("passive_damping", "passive_friction"),
    "tendons": TENDONS,
    "contact": ("foot_friction",),
    "body": ("mass_scale", "torso_com"),
    "sensors": SENSOR_KEYS,
}
MOTOR_PARAMS = ("peak", "cont", "tau_th", "no_load_speed", "friction", "armature")
TENDON_PARAMS = ("stiffness", "rest_offset")


def _check(section: dict, allowed: tuple, where: str) -> None:
    # Unknown keys would otherwise be ignored silently, hiding a typo in hand-written distributions.
    unknown = set(section) - set(allowed)
    if unknown:
        raise ValueError(f"sim2real.yaml {where}: unknown {sorted(unknown)}, allowed {list(allowed)}")


class Dist:
    """One parameter's distribution; ``spread`` scales its width (0 = always the mean)."""

    def __init__(self, spec: Any, spread: float, where: str) -> None:
        self.where = where
        self.lo = self.hi = None
        if isinstance(spec, (int, float, list)):
            self.kind, self.mean, self.std = "normal", torch.tensor(spec, dtype=torch.float32), torch.tensor(0.0)
        elif isinstance(spec, dict) and "uniform" in spec:
            _check(spec, ("uniform",), where)
            lo, hi = (torch.tensor(v, dtype=torch.float32) for v in spec["uniform"])
            mid, half = (lo + hi) / 2, (hi - lo) / 2 * spread
            self.kind, self.mean, self.std = "uniform", mid, half
        elif isinstance(spec, dict):
            _check(spec, ("mean", "std", "min", "max"), where)
            self.kind = "normal"
            self.mean = torch.tensor(spec.get("mean", 0.0), dtype=torch.float32)
            self.std = torch.tensor(spec.get("std", 0.0), dtype=torch.float32) * spread
            self.lo, self.hi = spec.get("min"), spec.get("max")
        else:
            raise ValueError(f"sim2real.yaml {where}: expected a number or a mapping, got {spec!r}")

    def sample(self, shape: tuple[int, ...], gen: torch.Generator, device: str) -> torch.Tensor:
        shape = shape + tuple(torch.broadcast_shapes(self.mean.shape, self.std.shape))
        mean, std = self.mean.to(device), self.std.to(device)
        if self.kind == "uniform":
            x = mean + std * (2 * torch.rand(shape, generator=gen, device=device) - 1)
        else:
            x = mean + std * torch.randn(shape, generator=gen, device=device)
        if self.lo is not None or self.hi is not None:
            x = x.clamp(min=self.lo, max=self.hi)
        return x


class Sim2Real:
    """Draws the profile's parameter distributions into a ``WarpSim`` built with ``per_world=True``."""

    def __init__(self, spec: dict, sim: WarpSim, torso_body: str, spread: float = 1.0, seed: int = 0) -> None:
        _check(spec, tuple(SCHEMA), "top level")
        for key, allowed in SCHEMA.items():
            _check(spec.get(key) or {}, allowed, key)
        self.sim, self.device, self.spread = sim, sim.device, spread
        self.gen = torch.Generator(device=sim.device).manual_seed(seed)
        self.sensors = dict(spec.get("sensors") or {})
        for k, v in self.sensors.items():
            if isinstance(v, dict):
                raise ValueError(f"sim2real.yaml sensors.{k}: give a value; sensor noise is not drawn per robot")
        self.writers = []
        m = sim.mjm
        self._motors(spec.get("motors") or {})
        self._joints(spec.get("joints") or {}, m)
        self._tendons(spec.get("tendons") or {}, m)
        self._contact(spec.get("contact") or {}, m)
        self._body(spec.get("body") or {}, m, torso_body)

    def sample(self, ids: torch.Tensor) -> None:
        """Draw new parameters for the robots ``ids``."""
        if len(ids):
            for write in self.writers:
                write(ids)

    def _dist(self, spec: Any, where: str) -> Dist:
        return Dist(spec, self.spread, where)

    def _draw(self, dist: Dist, ids: torch.Tensor, *shape: int) -> torch.Tensor:
        return dist.sample((len(ids), *shape), self.gen, self.device)

    def _motors(self, spec: dict) -> None:
        sim = self.sim
        if not spec:
            return
        if not sim.hw_units:
            print("sim2real: motors section skipped (only used with motor_model=hardware_v1)")
            return
        nominal = torch.tensor(sim.nominal["hw_mprm"], device=self.device)  # (nmotor, 11)
        nm = nominal.shape[0]
        per_type = {}
        for key in MOTOR_TYPES:
            if key in spec:
                _check(spec[key], MOTOR_PARAMS, f"motors.{key}")
                idx = [i for i, t in enumerate(sim.hw_motors) if t is MOTOR_TYPES[key]]
                per_type[key] = (idx, {p: self._dist(v, f"motors.{key}.{p}") for p, v in spec[key].items()})
        friction0 = torch.tensor([t.friction for t in sim.hw_motors], device=self.device)
        armature0 = torch.tensor([t.armature for t in sim.hw_motors], device=self.device)
        mprm, frictionloss, armature = sim.view("hw_mprm"), sim.view("dof_frictionloss"), sim.view("dof_armature")
        dof_of_joint = torch.tensor(sim.hw_dofs, device=self.device)

        def write(ids: torch.Tensor) -> None:
            n = len(ids)
            prm = nominal.expand(n, nm, -1).clone()
            fr, ar = friction0.expand(n, nm).clone(), armature0.expand(n, nm).clone()
            for idx, dists in per_type.values():
                k = len(idx)
                if "peak" in dists:
                    p = self._draw(dists["peak"], ids, k)
                    prm[:, idx, 7:11] *= (p / nominal[idx, 0])[..., None]
                    prm[:, idx, 0] = p
                if "no_load_speed" in dists:
                    v = self._draw(dists["no_load_speed"], ids, k)
                    prm[:, idx, 3:7] *= (v / nominal[idx, 6])[..., None]
                for p, col in (("cont", 1), ("tau_th", 2)):
                    if p in dists:
                        prm[:, idx, col] = self._draw(dists[p], ids, k)
                if "friction" in dists:
                    fr[:, idx] = self._draw(dists["friction"], ids, k)
                if "armature" in dists:
                    ar[:, idx] = self._draw(dists["armature"], ids, k)
            mprm[ids] = prm
            # A differential joint moves both of its motors, so it sees their sum (see WarpSim).
            jf = torch.zeros(n, len(sim.hw_dofs), device=self.device)
            ja = torch.zeros_like(jf)
            for kind, a, b, m1, m2 in sim.hw_units:
                if kind == 0:
                    jf[:, a], ja[:, a] = fr[:, m1], ar[:, m1]
                else:
                    jf[:, a] = jf[:, b] = fr[:, m1] + fr[:, m2]
                    ja[:, a] = ja[:, b] = ar[:, m1] + ar[:, m2]
            frictionloss[ids[:, None], dof_of_joint] = jf
            armature[ids[:, None], dof_of_joint] = ja

        self.writers.append(write)
        nj = len(sim.hw_dofs)
        for key, name in (("kp_scale", "hw_kp"), ("kd_scale", "hw_kd")):
            if key in spec:
                dist, view = self._dist(spec[key], f"motors.{key}"), sim.view(name)
                self.writers.append(lambda ids, d=dist, v=view: v.__setitem__(ids, self._draw(d, ids, nj)))

    def _joints(self, spec: dict, m: Any) -> None:
        names = self.sim.params.actuation.passive_tendon_chain.joint_names_expr
        dofs = torch.tensor([m.joint(n).dofadr[0] for n in names if n in _joint_names(m)], device=self.device)
        for key, field in (("passive_damping", "dof_damping"), ("passive_friction", "dof_frictionloss")):
            if key in spec:
                dist, view = self._dist(spec[key], f"joints.{key}"), self.sim.view(field)
                self.writers.append(
                    lambda ids, d=dist, v=view: v.__setitem__((ids[:, None], dofs), self._draw(d, ids, len(dofs)))
                )

    def _tendons(self, spec: dict, m: Any) -> None:
        sim = self.sim
        ls0 = torch.tensor(sim.nominal["tendon_lengthspring"], device=self.device)
        stiff, rest, switch_k = sim.view("tendon_stiffness"), sim.view("tendon_lengthspring"), sim.view("switch_k")
        for t, params in spec.items():
            _check(params, TENDON_PARAMS, f"tendons.{t}")
            for s in SIDES:
                versions = [
                    i for i in range(m.ntendon) if m.tendon(i).name in (f"{s}_{t}", f"{s}_{t}_j5", f"{s}_{t}_j6")
                ]
                vid = torch.tensor(versions, device=self.device)
                if "stiffness" in params:
                    dist = self._dist(params["stiffness"], f"tendons.{t}.stiffness")
                    if t in SWITCHED:
                        # The switcher rewrites switched tendons' stiffness from switch_k every step.
                        g = sim.switch_names.index(f"{s}_{t}")
                        self.writers.append(lambda ids, d=dist, g=g: switch_k.__setitem__((ids, g), self._draw(d, ids)))
                    else:
                        tid = m.tendon(f"{s}_{t}").id
                        self.writers.append(lambda ids, d=dist, i=tid: stiff.__setitem__((ids, i), self._draw(d, ids)))
                if "rest_offset" in params:
                    dist = self._dist(params["rest_offset"], f"tendons.{t}.rest_offset")
                    same = torch.isclose(ls0[vid, 0], ls0[vid, 1])

                    def write_rest(
                        ids: torch.Tensor, d: Dist = dist, vid: torch.Tensor = vid, same: torch.Tensor = same
                    ) -> None:
                        # One draw per cable, shared by its versions; a dead band keeps its lower end.
                        off = self._draw(d, ids)[:, None]
                        hi = ls0[vid, 1] + off
                        rest[ids[:, None], vid, 1] = hi
                        rest[ids[:, None], vid, 0] = torch.where(same, hi, ls0[vid, 0].expand_as(hi))

                    self.writers.append(write_rest)

    def _contact(self, spec: dict, m: Any) -> None:
        if "foot_friction" not in spec:
            return
        # MuJoCo combines two geoms' friction with max(), so the floor must change with the feet.
        geoms = [
            g
            for g in range(m.ngeom)
            if m.geom(g).name.endswith("_collision") and ("foot" in m.geom(g).name or "digit" in m.geom(g).name)
        ] + [m.geom("floor").id]
        gid = torch.tensor(geoms, device=self.device)
        dist, view = self._dist(spec["foot_friction"], "contact.foot_friction"), self.sim.view("geom_friction")
        self.writers.append(
            lambda ids: view.__setitem__((ids[:, None], gid, 0), self._draw(dist, ids)[:, None].expand(-1, len(geoms)))
        )

    def _body(self, spec: dict, m: Any, torso_body: str) -> None:
        sim = self.sim
        if "mass_scale" in spec:
            mass_dist = self._dist(spec["mass_scale"], "body.mass_scale")
            mass0 = torch.tensor(sim.nominal["body_mass"], device=self.device)
            inertia0 = torch.tensor(sim.nominal["body_inertia"], device=self.device)
            # subtree[b] = sum of the masses in b's subtree; MuJoCo Warp doesn't recompute it.
            sub = torch.zeros(m.nbody, m.nbody, device=self.device)
            for b in range(m.nbody):
                a = b
                while True:
                    sub[a, b] = 1.0
                    if a == 0:
                        break
                    a = int(m.body_parentid[a])
            mass, inertia, subtree = sim.view("body_mass"), sim.view("body_inertia"), sim.view("body_subtreemass")

            def write_mass(ids: torch.Tensor) -> None:
                scale = self._draw(mass_dist, ids, m.nbody)
                scale[:, 0] = 1.0  # body 0 is the world
                mm = mass0 * scale
                mass[ids] = mm
                inertia[ids] = inertia0 * scale[..., None]
                subtree[ids] = mm @ sub.T

            self.writers.append(write_mass)
        if "torso_com" in spec:
            dist, view = self._dist(spec["torso_com"], "body.torso_com"), sim.view("body_ipos")
            b = m.body(torso_body).id
            ipos0 = torch.tensor(sim.nominal["body_ipos"][b], device=self.device)
            self.writers.append(lambda ids: view.__setitem__((ids, b), ipos0 + self._draw(dist, ids).expand(-1, 3)))


def _joint_names(m: Any) -> set[str]:
    return {m.joint(j).name for j in range(m.njnt)}
