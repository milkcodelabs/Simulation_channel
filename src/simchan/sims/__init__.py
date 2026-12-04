"""Sim registry.

Each sim registers a name, a pydantic params model and a ``run(params, seed)``
function that returns :class:`simchan.framedata.FrameData`. The video spec
refers to sims by name, and its ``sim.params`` block is validated against the
params model, so a typo in a spec fails before anything is simulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel

from simchan.framedata import FrameData


@dataclass(frozen=True)
class SimEntry:
    name: str
    params_model: type[BaseModel]
    run: Callable[[BaseModel, int], FrameData]
    render_script: str  # file name under simchan/render/blender_scripts
    description: str
    series: tuple[str, ...] = ()  # names of the per-day series the sim writes, usable in chart overlays
    days_param: str = "days"  # params field holding the run length in days


def _registry() -> dict[str, SimEntry]:
    from .natural_selection import SpeedSelectionParams, run as ns_run

    entries = [
        SimEntry(
            name="natural_selection.speed",
            params_model=SpeedSelectionParams,
            run=ns_run,
            render_script="natural_selection_scene.py",
            description="Creatures with a heritable speed forage under an energy budget.",
            series=(
                "day_population",
                "day_mean_speed",
                "day_std_speed",
                "day_births",
                "day_deaths",
                "day_culled",
                "day_mean_food",
                "day_food_left",
            ),
        ),
    ]
    return {e.name: e for e in entries}


def get(name: str) -> SimEntry:
    reg = _registry()
    if name not in reg:
        raise KeyError(f"unknown sim {name!r}; known sims: {sorted(reg)}")
    return reg[name]


def names() -> list[str]:
    return sorted(_registry())
