"""Load a video spec and check it against the sim it names."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from simchan import sims

from .schema import ChartOverlay, VideoSpec


class SpecError(ValueError):
    """The spec is invalid. The message lists every problem found, one per line."""


def validate_spec(data: dict) -> tuple[VideoSpec, BaseModel]:
    """Validate a parsed spec. Returns the spec and the sim's validated params."""
    try:
        spec = VideoSpec.model_validate(data)
    except ValidationError as e:
        raise SpecError(_format(e)) from None
    try:
        entry = sims.get(spec.sim.name)
    except KeyError as e:
        raise SpecError(f"sim.name: {e.args[0]}") from None
    try:
        params = entry.params_model.model_validate(spec.sim.params)
    except ValidationError as e:
        raise SpecError(_format(e, prefix="sim.params")) from None

    problems: list[str] = []
    days = getattr(params, entry.days_param)
    for beat, scene in spec.scenes():
        where = f"beats[{beat.id}].scenes[{scene.id}]"
        if scene.days[1] >= days:
            problems.append(f"{where}.days: last day {scene.days[1]} is beyond the sim's {days} days (0..{days - 1})")
        for ov in scene.overlays:
            if isinstance(ov, ChartOverlay) and ov.series not in entry.series:
                problems.append(f"{where}.overlays: unknown series {ov.series!r}; known: {list(entry.series)}")
    if problems:
        raise SpecError("\n".join(problems))
    return spec, params


def load_spec(path: str | Path) -> tuple[VideoSpec, BaseModel]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SpecError(f"{path}: top level must be a mapping")
    return validate_spec(data)


def _format(e: ValidationError, prefix: str = "") -> str:
    lines = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"])
        if prefix:
            loc = f"{prefix}.{loc}" if loc else prefix
        lines.append(f"{loc}: {err['msg']}")
    return "\n".join(lines)
