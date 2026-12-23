// Shared DOM helpers, safe text/option builders, and gait shaping utilities.

export const DEG = 57.29577951308232;
export const $ = s => document.querySelector(s);

export function el(html) {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}

export function makeOption(value, label, selected = false) {
  const opt = document.createElement('option');
  opt.value = value;
  opt.textContent = label;
  if (selected) opt.selected = true;
  return opt;
}

export function slider(box, { label, min, max, step, value, fmt = v => v, oninput }) {
  const r = el(`<div class="sl"><label></label><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><span class="v"></span></div>`);
  r.querySelector('label').textContent = label;
  const inp = r.querySelector('input'), val = r.querySelector('.v');
  inp.setAttribute('aria-label', label);
  const show = () => { val.textContent = fmt(+inp.value); };
  inp.addEventListener('input', () => { show(); oninput(+inp.value); });
  show();
  box.appendChild(r);
  return { inp, set: v => { inp.value = v; show(); } };
}

export function section(box, title, note = '', open = false) {
  const d = document.createElement('details');
  d.className = 'sec';
  if (open) d.open = true;
  const sum = document.createElement('summary');
  sum.textContent = title;
  if (note) {
    sum.append(' ');
    const sm = document.createElement('small');
    sm.textContent = note;
    sum.appendChild(sm);
  }
  const body = document.createElement('div');
  d.append(sum, body);
  box.appendChild(d);
  return body;
}

export function segmented(root, attr, onPick) {
  root.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    root.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    onPick(b.dataset[attr], b);
  }));
}

export const defaultShape = () => ({ hipScale: 1, hipOffset: 0, winchDepth: 1, winchShift: 0 });

export function isShapeNeutral(s) {
  return s.hipScale === 1 && s.hipOffset === 0 && s.winchDepth === 1 && s.winchShift === 0;
}

export function effectiveGait(gait, shape, { launchOn, gateOn }) {
  const g = structuredClone(gait), s = shape;
  const mean = g.hip.reduce((a, k) => a + k[1], 0) / g.hip.length;
  g.hip = g.hip.map(([p, v]) => [p, mean + (v - mean) * s.hipScale + s.hipOffset / DEG]);
  const slack = Math.max(...g.winch.map(k => k[1]));
  g.winch = g.winch.map(([p, v]) => [((p + s.winchShift) % 1 + 1) % 1, v < slack ? slack + (v - slack) * s.winchDepth : v]).sort((a, b) => a[0] - b[0]);
  if (launchOn === false) delete g.launch;
  if (gateOn === false) delete g.gate;
  return g;
}

/**
 * Apply an edited curve (`hip` or `winch`) directly without shifting unrelated keyframes:
 * if shaping sliders are non-neutral, bake the other curve and reset shaping to neutral first.
 */
export function applyEditedCurve(app, kind, keys) {
  if (!isShapeNeutral(app.shape)) {
    const baked = effectiveGait(app.gait, app.shape, app);
    app.gait.hip = baked.hip;
    app.gait.winch = baked.winch;
    app.shape = defaultShape();
    app.syncShapeSliders?.();
  }
  app.gait[kind] = keys.map(([p, v]) => [p, v]);
}
