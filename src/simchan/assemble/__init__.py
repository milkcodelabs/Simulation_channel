"""Assembly step: frames + audio + captions -> final video, with FFmpeg.

Only the frame-encoding part exists so far. Overlays (titles, counters,
charts), narration, music ducking and burned-in or sidecar captions are the
next milestone.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def frames_to_mp4(frame_dirs: list[Path], fps: int, out: Path, crf: int = 18) -> Path:
    """Concatenate PNG frame folders (in order) into one H.264 MP4."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.with_suffix(".frames.txt")
    lines = []
    for d in frame_dirs:
        for f in sorted(Path(d).glob("frame_*.png")):
            lines.append(f"file '{f.resolve()}'\nduration {1 / fps:.6f}")
    if not lines:
        raise ValueError("no frames found")
    listing.write_text("\n".join(lines) + "\n")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
            "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
            "-movflags", "+faststart", str(out),
        ],
        check=True,
    )
    listing.unlink()
    return out
