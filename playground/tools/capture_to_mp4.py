"""Join a playground slow-motion capture (captures/<id>/f_*.jpg + meta.json, written by the web app's
"Save 0.1× video" through the dev server) into captures/<id>.mp4 (H.264, imageio-ffmpeg's bundled ffmpeg).

    python tools/capture_to_mp4.py captures/<id>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image


def main() -> None:
    d = Path(sys.argv[1])
    meta = json.loads((d / "meta.json").read_text())
    frames = sorted(d.glob("f_*.jpg"))
    if not frames:
        sys.exit(f"no frames in {d}")
    w, h = Image.open(frames[0]).size
    w, h = w - w % 2, h - h % 2
    out = d.with_suffix(".mp4")
    wr = imageio_ffmpeg.write_frames(str(out), (w, h), fps=meta.get("fps", 30), codec="libx264", quality=8,
                                     macro_block_size=2, output_params=["-pix_fmt", "yuv420p"])
    wr.send(None)
    for f in frames:
        wr.send(np.asarray(Image.open(f).convert("RGB").crop((0, 0, w, h))).tobytes())
    wr.close()
    print(f"{len(frames)} frames ({meta.get('slow')}x slow motion) -> {out}")


if __name__ == "__main__":
    main()
