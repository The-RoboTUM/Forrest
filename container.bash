#!/usr/bin/env bash
# container.bash - the Forrest dev container on Linux and macOS (Windows: container.ps1, same options).
# Works with bash 3.2 (macOS default).
#
# Lifecycle:
#   (no args)         Start the dev container and attach VS Code to it
#   -t, --terminal    Start the container and open a shell in it
#   -b, --build       Force a rebuild of the image          (-b -c: clean rebuild, no cache)
#   -s, --stop        Stop the container (keeps it)
#   -d, --delete      Stop and remove the container
#   -r, --reconfigure Re-run env_setup.sh (image name)
#   --status          Show platform, GPU/GUI detection, container state
#
# Run things (the container is built and started if needed; the first start generates the decimated meshes):
#   --test            Fast test suites (pytest tendons; pytest -m "not slow" in mujoco/)
#   --run -- CMD...   Run any command in the container, e.g.  --run -- forrest-train --dry-run
#
# Options (any mode):
#   --no-gui          Do not mount a display (headless: videos still work)
#   --no-gpu          Do not use the NVIDIA GPU even if present
#   --dry-run         Print the docker commands instead of running them
#   --gui-help        Print the one-time GUI setup for this platform
#
# Platform behaviour (automatic):
#   Linux  : GUI via X11 (gui-linux.yaml, xhost +local:), GPU via the NVIDIA container toolkit (gpu.yaml) when available
#   macOS  : GUI via XQuartz (gui-mac.yaml), no GPU; CPU torch image; videos use MUJOCO_GL=osmesa
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER_DIR="$REPO_ROOT/.docker"
COMPOSE_FILE="$DOCKER_DIR/docker-compose.yaml"
ENV_FILE="$DOCKER_DIR/.env"
CHECKSUM_FILE="$DOCKER_DIR/.build_checksum"
SERVICE="dev"

GREEN='\033[0;32m'; RED='\033[0;31m'; CYAN='\033[0;36m'; YELLOW='\033[0;33m'; NC='\033[0m'
_info() { printf "${CYAN}-> %s${NC}\n" "$*"; }
_ok()   { printf "${GREEN}OK %s${NC}\n" "$*"; }
_warn() { printf "${YELLOW}!! %s${NC}\n" "$*"; }
_err()  { printf "${RED}XX %s${NC}\n" "$*" >&2; exit 1; }

if [ -f /.dockerenv ] || [ -f /run/.containerenv ]; then
    _err "Already inside the container - run container.bash on the host"
fi

PLATFORM="${FORREST_PLATFORM:-}"            # override for testing: linux | mac
if [ -z "$PLATFORM" ]; then
    case "$(uname -s)" in
        Linux*)  PLATFORM=linux ;;
        Darwin*) PLATFORM=mac ;;
        MINGW*|MSYS*|CYGWIN*) PLATFORM=windows ;;
        *) _err "Unsupported OS: $(uname -s)" ;;
    esac
fi

MODE="attach"; FORCE_BUILD=0; CLEAN_BUILD=0; NO_GUI=0; NO_GPU=0; DRY_RUN=0
REST=()
while [ $# -gt 0 ]; do
    case "$1" in
        -t|--terminal)    MODE="terminal"; shift ;;
        -b|--build)       MODE="build"; FORCE_BUILD=1; shift ;;
        -c|--clean)       CLEAN_BUILD=1; shift ;;
        -s|--stop)        MODE="stop"; shift ;;
        -d|--delete)      MODE="delete"; shift ;;
        -r|--reconfigure) MODE="reconfigure"; shift ;;
        --status)         MODE="status"; shift ;;
        --test)           MODE="test"; shift ;;
        --run)            MODE="run"; shift ;;
        --no-gui)         NO_GUI=1; shift ;;
        --no-gpu)         NO_GPU=1; shift ;;
        --dry-run)        DRY_RUN=1; shift ;;
        --gui-help)       MODE="gui-help"; shift ;;
        --)               shift; REST=("$@"); break ;;
        -h|--help)        sed -n '/^# Lifecycle/,/^set -euo/p' "${BASH_SOURCE[0]}" | grep '^#' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)                _err "Unknown option: $1 (see --help)" ;;
    esac
done

if [ "$MODE" = "gui-help" ]; then
    case "$PLATFORM" in
        linux) echo "Linux: nothing to install. An X11 or XWayland session is needed; container.bash runs 'xhost +local:' for you." ;;
        mac)
            echo "macOS one-time GUI setup:"
            echo "  1. brew install --cask xquartz      (then log out and back in once)"
            echo "  2. open -a XQuartz ; Settings > Security > tick 'Allow connections from network clients' ; restart XQuartz"
            echo "  3. container.bash starts XQuartz and runs: xhost +localhost"
            echo "No GPU in Docker on macOS: the CPU torch image is used; videos render with osmesa (software)."
            ;;
    esac
    exit 0
fi
[ "$PLATFORM" != "windows" ] || _err "Windows detected - use container.ps1 (PowerShell) instead"

HAS_GPU=0
if [ "$PLATFORM" = "linux" ] && [ "$NO_GPU" = "0" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        if docker info 2>/dev/null | grep -qi 'runtimes:.*nvidia'; then
            HAS_GPU=1
        else
            _warn "NVIDIA GPU found but Docker has no 'nvidia' runtime - install nvidia-container-toolkit; continuing on CPU"
        fi
    fi
fi
OVERLAYS=()
[ "$NO_GUI" = "0" ] && OVERLAYS+=("gui-$PLATFORM.yaml")
[ "$HAS_GPU" = "1" ] && OVERLAYS+=("gpu.yaml")
if [ "$HAS_GPU" = "1" ]; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"; MUJOCO_GL=egl
else
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"; MUJOCO_GL=osmesa
fi
export TORCH_INDEX_URL MUJOCO_GL

_compose() {
    local args=(--env-file "$ENV_FILE" -f "$COMPOSE_FILE") f
    for f in "${OVERLAYS[@]+"${OVERLAYS[@]}"}"; do args+=(-f "$DOCKER_DIR/$f"); done
    if [ "$DRY_RUN" = "1" ]; then echo "docker compose ${args[*]} $*"; return 0; fi
    docker compose "${args[@]}" "$@"
}
_env_get() { grep -E "^$1=" "$ENV_FILE" 2>/dev/null | head -1 | cut -d= -f2-; }
_hash() { if command -v sha256sum >/dev/null 2>&1; then sha256sum | cut -d' ' -f1; else shasum -a 256 | cut -d' ' -f1; fi; }

_build_if_needed() {
    local image current cached=""
    image="$(_env_get IMAGE_NAME)"; image="${image:-forrest}"
    # rebuild when the Dockerfile, the dependency lists or the torch build change
    current="$( { cat "$DOCKER_DIR/Dockerfile" "$REPO_ROOT/requirements.txt" "$REPO_ROOT/tendons/pyproject.toml" \
                      "$REPO_ROOT/mujoco/pyproject.toml"; echo "$TORCH_INDEX_URL $(_env_get UID) $(_env_get GID) $image"; } | _hash)"
    [ -f "$CHECKSUM_FILE" ] && cached="$(cat "$CHECKSUM_FILE")"
    if [ "$current" != "$cached" ] || [ "$FORCE_BUILD" = "1" ] || ! docker image inspect "$image:dev" >/dev/null 2>&1; then
        _info "Building image $image:dev (torch: $TORCH_INDEX_URL) ..."
        local cache=(); [ "$CLEAN_BUILD" = "1" ] && cache=(--no-cache)
        # plain `docker build`: `docker compose build` can stop on a Bake permission prompt in some Docker Desktop versions
        local cmd=(docker build -f "$DOCKER_DIR/Dockerfile" --target dev "${cache[@]+"${cache[@]}"}"
                   --build-arg "TORCH_INDEX_URL=$TORCH_INDEX_URL" --build-arg "UID=$(_env_get UID)"
                   --build-arg "GID=$(_env_get GID)" --build-arg "USERNAME=$(_env_get USERNAME)" -t "$image:dev" "$REPO_ROOT")
        if [ "$DRY_RUN" = "1" ]; then
            echo "${cmd[*]}"
        else
            "${cmd[@]}"; echo "$current" > "$CHECKSUM_FILE"; _ok "Image built"
        fi
    fi
}

_prepare_gui() {
    if [ "$NO_GUI" = "1" ] || [ "$DRY_RUN" = "1" ]; then return 0; fi
    case "$PLATFORM" in
        linux) command -v xhost >/dev/null 2>&1 && xhost +local: >/dev/null 2>&1 || true ;;
        mac)
            if ! pgrep -x Xquartz >/dev/null 2>&1; then
                _info "Starting XQuartz ..."; open -a XQuartz || _warn "XQuartz not installed (container.bash --gui-help)"; sleep 3
            fi
            local xh=/opt/X11/bin/xhost; command -v xhost >/dev/null 2>&1 && xh=xhost
            "$xh" +localhost >/dev/null 2>&1 || _warn "could not run xhost +localhost (XQuartz running with network clients allowed? --gui-help)"
            ;;
    esac
}

_exec() {  # TTY only when stdin is a terminal
    local tty=(-T); [ -t 0 ] && tty=()
    _compose exec "${tty[@]+"${tty[@]}"}" -e "MUJOCO_GL=$MUJOCO_GL" "$SERVICE" "$@"
}

_ensure_running() {
    _prepare_gui
    _compose up -d --no-build "$SERVICE"
    # meshes_decimated/ is gitignored; generate it once (about 20 s)
    if [ ! -d "$REPO_ROOT/models/complex/meshes_decimated" ]; then
        _info "Generating the decimated meshes ..."; _exec forrest-decimate-meshes
    fi
}

if [ "$DRY_RUN" = "0" ]; then
    command -v docker >/dev/null 2>&1 || _err "docker not found - install Docker (Desktop on macOS)"
    docker compose version >/dev/null 2>&1 || _err "docker compose v2 not found - update Docker"
fi
[ -f "$ENV_FILE" ] || "$DOCKER_DIR/env_setup.sh"

case "$MODE" in
    status)
        echo "platform      : $PLATFORM ($(uname -m))"
        echo "NVIDIA GPU    : $([ "$HAS_GPU" = 1 ] && echo yes || echo no)   torch build: $TORCH_INDEX_URL"
        echo "GUI overlay   : $([ "$NO_GUI" = 1 ] && echo none || echo "gui-$PLATFORM.yaml")   MUJOCO_GL: $MUJOCO_GL"
        echo "env file      : $ENV_FILE"; sed 's/^/                /' "$ENV_FILE"
        [ "$DRY_RUN" = "1" ] || _compose ps || true
        ;;
    stop)         _info "Stopping dev container..."; _compose stop "$SERVICE" ;;
    delete)       _info "Removing dev container..."; _compose down; rm -f "$CHECKSUM_FILE" ;;
    reconfigure)  _compose stop "$SERVICE" || true; "$DOCKER_DIR/env_setup.sh" --reconfigure ;;
    build)        _build_if_needed ;;
    terminal)     _build_if_needed; _ensure_running; _info "Attaching terminal ..."; _exec bash ;;
    attach)
        _build_if_needed; _ensure_running
        command -v code >/dev/null 2>&1 || _err "'code' CLI not found - install the VS Code shell command, or use -t/--terminal"
        if [ "$DRY_RUN" = "1" ]; then echo "code --folder-uri vscode-remote://attached-container+<hex container id>/forrest"; exit 0; fi
        CID="$(_compose ps -q "$SERVICE")"
        HEX="$(printf '%s' "$CID" | od -An -tx1 | tr -d ' \n')"
        _info "Opening VS Code attached to the dev container ..."
        code --folder-uri "vscode-remote://attached-container+${HEX}/forrest"
        ;;
    test)
        _build_if_needed; _ensure_running
        _exec pytest -q tendons
        _exec bash -c 'cd mujoco && pytest -q -m "not slow"'
        ;;
    run)
        [ "${#REST[@]}" -gt 0 ] || _err "--run needs a command after --"
        _build_if_needed; _ensure_running; _exec "${REST[@]}"
        ;;
esac
