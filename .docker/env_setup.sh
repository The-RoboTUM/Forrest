#!/usr/bin/env bash
# Writes .docker/.env for the Forrest dev container (Linux / macOS; Windows uses env_setup.ps1).
# Run automatically by container.bash; `container.bash --reconfigure` asks again. Works with bash 3.2 (macOS default).
set -euo pipefail

DOCKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$DOCKER_DIR/.env"
RECONFIGURE=0
[ "${1:-}" = "--reconfigure" ] && RECONFIGURE=1

IMAGE_NAME=""
[ -f "$ENV_FILE" ] && [ "$RECONFIGURE" = "0" ] && IMAGE_NAME="$(grep -E '^IMAGE_NAME=' "$ENV_FILE" | cut -d= -f2- || true)"
if [ -z "$IMAGE_NAME" ]; then
    reply=""
    [ -t 0 ] && read -r -p "Image name [forrest]: " reply || true
    IMAGE_NAME="${reply:-forrest}"
fi

TIMEZONE_VAL="$(cat /etc/timezone 2>/dev/null || readlink /etc/localtime 2>/dev/null | sed 's#.*/zoneinfo/##' || echo UTC)"
cat > "$ENV_FILE" <<EOT
IMAGE_NAME=${IMAGE_NAME}
UID=$(id -u)
GID=$(id -g)
USERNAME=$(id -un)
TIMEZONE=${TIMEZONE_VAL:-UTC}
EOT
echo "Wrote $ENV_FILE"
cat "$ENV_FILE"
