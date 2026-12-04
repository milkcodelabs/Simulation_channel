"""Plain per-frame simulation output, shared by every sim and every renderer.

A run is stored as one ``.npz`` file (NumPy only, so Blender's bundled Python
can read it without extra packages). It holds:

* ``meta``: a JSON string (sim name, seed, params, ...).
* ``frame_day`` and ``frame_time``: one entry per recorded frame.
* For each entity group ``g`` (for example ``agent`` and ``food``), a ragged
  frame-major table: ``g/offsets`` has ``n_frames + 1`` entries, and the rows of
  frame ``i`` are ``g/<column>[offsets[i]:offsets[i+1]]``. Every group has an
  integer ``id`` column that is stable for the life of an entity, so a renderer
  can follow one entity from frame to frame.
* ``series/<name>``: free-form 1D arrays, such as per-day statistics for charts.

The format is deliberately boring so that a renderer never imports sim code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1


@dataclass
class FrameData:
    meta: dict
    frame_day: np.ndarray
    frame_time: np.ndarray
    groups: dict[str, dict[str, np.ndarray]]  # group -> column -> flat array, plus "offsets"
    series: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return len(self.frame_day)

    def frame(self, group: str, i: int) -> dict[str, np.ndarray]:
        g = self.groups[group]
        a, b = g["offsets"][i], g["offsets"][i + 1]
        return {k: v[a:b] for k, v in g.items() if k != "offsets"}

    def frames_for_days(self, first_day: int, last_day: int) -> np.ndarray:
        """Indices of recorded frames whose day is in ``[first_day, last_day]``."""
        return np.flatnonzero((self.frame_day >= first_day) & (self.frame_day <= last_day))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "meta": np.asarray(json.dumps({"format_version": FORMAT_VERSION, **self.meta})),
            "frame_day": self.frame_day,
            "frame_time": self.frame_time,
        }
        for g, cols in self.groups.items():
            for c, arr in cols.items():
                arrays[f"{g}/{c}"] = arr
        for name, arr in self.series.items():
            arrays[f"series/{name}"] = arr
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FrameData":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            groups: dict[str, dict[str, np.ndarray]] = {}
            series: dict[str, np.ndarray] = {}
            for key in z.files:
                if "/" not in key:
                    continue
                head, col = key.split("/", 1)
                if head == "series":
                    series[col] = z[key]
                else:
                    groups.setdefault(head, {})[col] = z[key]
            return cls(meta, z["frame_day"], z["frame_time"], groups, series)


class FrameRecorder:
    """Accumulates frames during a run and builds a :class:`FrameData`."""

    def __init__(self) -> None:
        self._day: list[int] = []
        self._time: list[float] = []
        self._cols: dict[str, dict[str, list[np.ndarray]]] = {}
        self._counts: dict[str, list[int]] = {}

    def add_frame(self, day: int, time: float, groups: dict[str, dict[str, np.ndarray]]) -> None:
        if self._cols and set(groups) != set(self._cols):
            raise ValueError("every frame must contain the same entity groups")
        self._day.append(day)
        self._time.append(time)
        for g, cols in groups.items():
            if "id" not in cols:
                raise ValueError(f"group {g!r} needs an 'id' column")
            n = len(cols["id"])
            store = self._cols.setdefault(g, {})
            if store and set(cols) != set(store):
                raise ValueError(f"group {g!r} changed columns between frames")
            for c, arr in cols.items():
                arr = np.asarray(arr)
                if len(arr) != n:
                    raise ValueError(f"column {g}/{c} has {len(arr)} rows, expected {n}")
                store.setdefault(c, []).append(arr.copy())
            self._counts.setdefault(g, []).append(n)

    def finish(self, meta: dict, series: dict[str, np.ndarray] | None = None) -> FrameData:
        groups: dict[str, dict[str, np.ndarray]] = {}
        for g, cols in self._cols.items():
            out = {c: np.concatenate(parts) for c, parts in cols.items()}
            out["offsets"] = np.concatenate([[0], np.cumsum(self._counts[g])]).astype(np.int64)
            groups[g] = out
        return FrameData(
            meta=meta,
            frame_day=np.asarray(self._day, dtype=np.int64),
            frame_time=np.asarray(self._time, dtype=np.float64),
            groups=groups,
            series=dict(series or {}),
        )
