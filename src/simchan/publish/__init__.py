"""Publish step: upload to YouTube through the Data API (not implemented yet).

Human review gate: an upload needs an ``approved.json`` next to the final
video, written by ``simchan approve <run_dir>`` after a person has watched it.
The approval stores the video file's SHA-256, so re-rendering after approval
invalidates it. Uploads go up as ``private`` by default; going public is a
separate, explicit step.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class NotApproved(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def approve(video: Path, reviewer: str) -> Path:
    record = {
        "video": video.name,
        "sha256": _sha256(video),
        "reviewer": reviewer,
        "approved_at": datetime.now(timezone.utc).isoformat(),
    }
    path = video.parent / "approved.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def check_approved(video: Path) -> dict:
    path = video.parent / "approved.json"
    if not path.exists():
        raise NotApproved(f"{video} has not been reviewed; run `simchan approve {video.parent}`")
    record = json.loads(path.read_text())
    if record.get("sha256") != _sha256(video):
        raise NotApproved(f"{video} changed after it was approved; review it again")
    return record


def upload(video: Path, spec) -> str:
    check_approved(video)
    raise NotImplementedError("YouTube upload is a later milestone; see docs/architecture.md")
