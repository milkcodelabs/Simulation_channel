"""Turn a spec plus sim output into a render plan: which sim frame each video frame shows.

Beat durations come from the voiceover (seconds per beat id). Before TTS
exists, or for a quick preview, they are estimated from the word count.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from simchan.framedata import FrameData
from simchan.spec.schema import VideoSpec

WORDS_PER_SECOND = 2.6  # typical narration pace; only used when there is no audio yet


@dataclass
class ScenePlan:
    id: str
    beat_id: str
    start_time: float  # seconds from the start of the video
    duration: float
    first_video_frame: int
    sim_frames: list[float]  # one fractional sim-frame index per video frame
    camera: dict
    color_by: str
    overlays: list[dict]


@dataclass
class RenderPlan:
    video_id: str
    data_path: str
    fps: int
    resolution: tuple[int, int]
    engine: str
    samples: int
    style: str
    sim_meta: dict
    color_range: tuple[float, float]
    scenes: list[ScenePlan] = field(default_factory=list)

    @property
    def total_frames(self) -> int:
        return sum(len(s.sim_frames) for s in self.scenes)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))
        return path


def estimate_beat_seconds(spec: VideoSpec) -> dict[str, float]:
    return {b.id: len(b.narration.split()) / (WORDS_PER_SECOND * spec.voice.speed) for b in spec.beats}


def build_plan(
    spec: VideoSpec,
    data: FrameData,
    data_path: str | Path,
    beat_seconds: dict[str, float] | None = None,
) -> RenderPlan:
    beat_seconds = beat_seconds or estimate_beat_seconds(spec)
    fps = spec.render.fps
    speeds = data.groups["agent"]["speed"] if "agent" in data.groups else np.array([1.0])
    if spec.render.color_range is not None:
        lo, hi = spec.render.color_range
    else:
        lo, hi = np.percentile(speeds, [5, 95]) if speeds.size else (0.0, 1.0)
    plan = RenderPlan(
        video_id=spec.id,
        data_path=str(Path(data_path).resolve()),
        fps=fps,
        resolution=tuple(spec.render.resolution),
        engine=spec.render.engine,
        samples=spec.render.samples,
        style=spec.render.style,
        sim_meta=data.meta,
        color_range=(float(lo), float(max(hi, lo + 1e-6))),
    )
    t = 0.0
    frame = 0
    for beat in spec.beats:
        beat_len = beat_seconds[beat.id] + beat.pad_after
        total_w = sum(s.weight for s in beat.scenes)
        for scene in beat.scenes:
            dur = beat_len * scene.weight / total_w
            n = max(1, int(round(dur * fps)))
            idx = data.frames_for_days(*scene.days)
            if idx.size == 0:
                raise ValueError(f"scene {scene.id}: sim has no frames for days {scene.days}")
            sim_frames = np.linspace(idx[0], idx[-1], n).tolist()
            plan.scenes.append(
                ScenePlan(
                    id=scene.id,
                    beat_id=beat.id,
                    start_time=t,
                    duration=n / fps,
                    first_video_frame=frame,
                    sim_frames=sim_frames,
                    camera=scene.camera.model_dump(),
                    color_by=scene.color_by,
                    overlays=[o.model_dump() for o in scene.overlays],
                )
            )
            t += n / fps
            frame += n
    return plan
