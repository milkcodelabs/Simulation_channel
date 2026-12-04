"""Render step: run a sim's Blender scene script headless, one process per scene.

One process per scene keeps memory bounded, lets scenes render in parallel or
on different machines (a rented GPU box only needs this package, Blender and
the plan + .npz), and makes a failed scene cheap to retry.

Blender is found in this order:
1. ``$SIMCHAN_BLENDER``: path to a Blender executable.
2. ``blender`` on ``PATH``.
3. ``$SIMCHAN_BPY_PYTHON``: a Python interpreter with the ``bpy`` wheel installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from importlib import resources
from pathlib import Path

from simchan.timeline import RenderPlan


class BlenderNotFound(RuntimeError):
    pass


def script_path(name: str) -> Path:
    return Path(str(resources.files("simchan.render") / "blender_scripts" / name))


def blender_command(script: Path, script_args: list[str]) -> list[str]:
    exe = os.environ.get("SIMCHAN_BLENDER") or shutil.which("blender")
    if exe:
        return [exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--", *script_args]
    py = os.environ.get("SIMCHAN_BPY_PYTHON")
    if py:
        return [py, str(script), "--", *script_args]
    raise BlenderNotFound(
        "No Blender found. Install Blender and put it on PATH, or set SIMCHAN_BLENDER to its executable, "
        "or set SIMCHAN_BPY_PYTHON to a Python that has the bpy wheel."
    )


def render_scene(
    plan_path: Path,
    plan: RenderPlan,
    scene_id: str,
    out_dir: Path,
    script: str,
    *,
    scale: int = 100,
    samples: int | None = None,
    max_frames: int | None = None,
    cpu_only: bool = False,
) -> Path:
    if scene_id not in {s.id for s in plan.scenes}:
        raise KeyError(f"no scene {scene_id!r} in plan")
    target = out_dir / scene_id
    args = ["--plan", str(plan_path), "--scene", scene_id, "--out", str(target), "--scale", str(scale)]
    if samples:
        args += ["--samples", str(samples)]
    if max_frames:
        args += ["--max-frames", str(max_frames)]
    if cpu_only:
        args += ["--device", "cpu"]
    subprocess.run(blender_command(script_path(script), args), check=True)
    return target
