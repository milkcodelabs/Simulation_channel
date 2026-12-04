"""The video spec: the only thing the AI writes per video.

A spec names one sim and its parameters, the narration split into beats, and
for each beat the scenes that show it. Everything else (simulation, render,
voice, assembly, upload) is deterministic code driven by this file.

Timing model: a beat lasts as long as its narration audio plus ``pad_after``
seconds. The beat's scenes share that time in proportion to their ``weight``.
A scene shows a range of sim days, time-stretched to fit its share, so the
writer never has to count frames.

All models forbid unknown keys, so a typo fails validation instead of being
silently ignored.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SPEC_VERSION = 1


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SimSpec(_Strict):
    name: str = Field(description="Registered sim name, e.g. natural_selection.speed.")
    seed: int = Field(ge=0)
    params: dict = Field(default_factory=dict, description="Validated against the sim's own params model.")


class CameraSpec(_Strict):
    preset: Literal["overview", "orbit", "follow", "closeup"] = "orbit"
    distance: float | None = Field(None, gt=0, description="Override the preset's distance from the target.")
    height_deg: float = Field(45.0, ge=5, le=90, description="Elevation angle above the ground.")
    orbit_deg: float = Field(30.0, description="Total orbit over the scene; 0 for a still camera.")
    follow_id: int | None = Field(None, description="Entity id to follow (preset 'follow').")

    @model_validator(mode="after")
    def _follow_needs_id(self) -> "CameraSpec":
        if self.preset == "follow" and self.follow_id is None:
            raise ValueError("camera preset 'follow' needs follow_id")
        return self


class TitleOverlay(_Strict):
    type: Literal["title"]
    text: str
    subtitle: str | None = None


class LabelOverlay(_Strict):
    type: Literal["label"]
    text: str
    position: Literal["top", "bottom", "top_left", "top_right"] = "top_left"


class ChartOverlay(_Strict):
    type: Literal["chart"]
    series: str = Field(description="A series name from the sim output, e.g. day_mean_speed.")
    kind: Literal["line", "histogram"] = "line"
    position: Literal["left", "right", "bottom_right", "bottom_left"] = "bottom_right"
    reference: float | None = Field(None, description="Draw a horizontal reference line, e.g. a predicted optimum.")
    reference_label: str | None = None


class CounterOverlay(_Strict):
    type: Literal["counter"]
    what: Literal["day", "population", "mean_speed"]
    position: Literal["top", "top_left", "top_right"] = "top_right"


Overlay = Annotated[Union[TitleOverlay, LabelOverlay, ChartOverlay, CounterOverlay], Field(discriminator="type")]


class SceneSpec(_Strict):
    id: str
    days: tuple[int, int] = Field(description="Inclusive range of sim days shown, e.g. [0, 3].")
    weight: float = Field(1.0, gt=0, description="Share of the beat's duration relative to sibling scenes.")
    camera: CameraSpec = Field(default_factory=CameraSpec)
    color_by: Literal["speed", "none"] = "speed"
    overlays: list[Overlay] = Field(default_factory=list)

    @field_validator("days")
    @classmethod
    def _ordered(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] < 0 or v[1] < v[0]:
            raise ValueError("days must be [first, last] with 0 <= first <= last")
        return v


class BeatSpec(_Strict):
    id: str
    narration: str = Field(min_length=1, description="Exactly what the voice says during this beat.")
    pad_after: float = Field(0.4, ge=0, le=10, description="Seconds of silence after the narration.")
    mood: Literal["calm", "curious", "playful", "tense", "ominous", "driving", "triumphant", "outro"] = Field(
        "curious", description="Drives the music arrangement for this beat."
    )
    scenes: list[SceneSpec] = Field(min_length=1)


class VoiceSpec(_Strict):
    engine: Literal["kokoro", "f5-tts", "piper"] = "kokoro"
    voice: str = "af_heart"
    speed: float = Field(1.0, gt=0.5, lt=2.0)


class MusicSpec(_Strict):
    palette: Literal["diorama", "neon", "documentary"] | None = Field(
        None, description="Procedural music palette; defaults to the one matching render.style."
    )
    seed: int = Field(0, ge=0, description="Varies the generated track while keeping the palette.")


class RenderSpec(_Strict):
    resolution: tuple[int, int] = (1920, 1080)
    fps: int = Field(30, ge=12, le=120)
    engine: Literal["cycles", "eevee"] = "cycles"
    samples: int = Field(64, ge=1, le=4096)
    style: Literal["diorama", "neon", "documentary"] = Field(
        "neon", description="Look preset: materials, lighting, camera lens, overlay theme and default music palette."
    )
    color_range: tuple[float, float] | None = Field(
        None, description="Trait values mapped to the ends of the colour scale. Default: 5th-95th percentile of the run."
    )


class PublishSpec(_Strict):
    privacy: Literal["private", "unlisted", "public"] = "private"
    category_id: int = Field(28, description="YouTube category; 28 is Science & Technology.")
    made_for_kids: bool = False
    publish_at: str | None = Field(None, description="ISO 8601 time to go public; needs privacy 'private'.")


class VideoSpec(_Strict):
    spec_version: Literal[1] = SPEC_VERSION
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$", description="Slug used for output folders.")
    title: str = Field(max_length=100)  # YouTube's title limit
    description: str = Field(max_length=5000)
    tags: list[str] = Field(default_factory=list)
    sim: SimSpec
    render: RenderSpec = Field(default_factory=RenderSpec)
    voice: VoiceSpec = Field(default_factory=VoiceSpec)
    music: MusicSpec = Field(default_factory=MusicSpec)
    beats: list[BeatSpec] = Field(min_length=1)
    publish: PublishSpec = Field(default_factory=PublishSpec)

    @model_validator(mode="after")
    def _unique_ids(self) -> "VideoSpec":
        beat_ids = [b.id for b in self.beats]
        scene_ids = [s.id for b in self.beats for s in b.scenes]
        for kind, ids in (("beat", beat_ids), ("scene", scene_ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                raise ValueError(f"duplicate {kind} ids: {dupes}")
        if sum(len(t) + 1 for t in self.tags) > 500:
            raise ValueError("tags exceed YouTube's 500-character limit")
        return self

    def scenes(self) -> list[tuple[BeatSpec, SceneSpec]]:
        return [(b, s) for b in self.beats for s in b.scenes]
