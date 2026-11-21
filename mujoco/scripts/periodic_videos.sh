#!/usr/bin/env bash
# Render videos of the newest checkpoint of a training run every N seconds, until training ends.
#
#   scripts/periodic_videos.sh <run_dir> [interval_s=600] [speeds="1.0 2.0 3.2"] [python=python]
#
# Videos go to <run_dir>/videos/<checkpoint>_v<speed>.mp4 (one set per checkpoint), gait statistics to
# <run_dir>/videos/gait_stats.txt. The loop stops after the training process (forrest-train) has exited
# and the final checkpoint has been rendered.
set -u
RUN_DIR=$1
INTERVAL=${2:-600}
SPEEDS=${3:-"1.0 2.0 3.2"}
PY=${4:-python}
cd "$(dirname "$0")/.."
mkdir -p "$RUN_DIR/videos"
last=""
while true; do
    training=$(pgrep -f "forrest-train|forrest_mujoco.cli.train" >/dev/null && echo yes || echo no)
    ckpt=$(ls -t "$RUN_DIR"/model_*.pt 2>/dev/null | head -1)
    if [ -n "$ckpt" ] && [ "$ckpt" != "$last" ]; then
        for v in $SPEEDS; do
            echo "== $(date +%H:%M) $(basename "$ckpt") speed $v" >> "$RUN_DIR/videos/gait_stats.txt"
            MUJOCO_GL=egl $PY -m forrest_mujoco.cli.play "$ckpt" --speed "$v" --seconds 6 2>&1 \
                | grep -E "commanded|leg |stride|video:" >> "$RUN_DIR/videos/gait_stats.txt"
        done
        last=$ckpt
    fi
    [ "$training" = "no" ] && break
    sleep "$INTERVAL"
done
echo "== done $(date +%H:%M)" >> "$RUN_DIR/videos/gait_stats.txt"
