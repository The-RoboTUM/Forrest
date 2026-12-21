"""Join a playground slow-motion capture (`playground/captures/<id>/f_*.jpg` + `meta.json`, written by the web
app's "Save 0.1× video" through the dev server) into `playground/captures/<id>.mp4` (H.264, imageio-ffmpeg's
bundled ffmpeg).

    python playground/tools/capture_to_mp4.py playground/captures/<id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python playground/tools/capture_to_mp4.py <captures_dir>")
    d = Path(sys.argv[1]).resolve()
    if not d.is_dir():
        sys.exit(f"capture directory not found: {d}")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    frames = sorted(d.glob("f_*.jpg"))
    if not frames:
        sys.exit(f"no frames in {d}")
    with Image.open(frames[0]) as first:
        w, h = first.size
    w, h = w - w % 2, h - h % 2
    # Append `.mp4` rather than `with_suffix` so folder names with dots (e.g. `2.5_m_s`) are not truncated.
    out = d.with_name(d.name + ".mp4")
    wr = imageio_ffmpeg.write_frames(
        str(out),
        (w, h),
        fps=meta.get("fps", 30),
        codec="libx264",
        quality=8,
        macro_block_size=2,
        output_params=["-pix_fmt", "yuv420p"],
    )
    wr.send(None)
    try:
        for f in frames:
            with Image.open(f) as im:
                wr.send(np.asarray(im.convert("RGB").crop((0, 0, w, h))).tobytes())
    finally:
        wr.close()
    print(f"{len(frames)} frames ({meta.get('slow')}x slow motion) -> {out}")


if __name__ == "__main__":
    main()
