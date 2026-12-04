"""Render one scene of a natural_selection.speed video in Blender (headless).

Runs inside Blender's Python, so it uses only bpy, numpy and the standard
library, and never imports simchan:

    blender -b --factory-startup --python natural_selection_scene.py -- \
        --plan plan.json --scene hook-wide --out frames/hook-wide

or, with the ``bpy`` wheel installed in a matching Python:

    python natural_selection_scene.py -- --plan plan.json --scene hook-wide --out ...

Writes PNG frames ``frame_0001.png`` ... into ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

# ----------------------------------------------------------------------------- styles
# Three looks for the same sim. Colours are linear RGB unless written as hex
# (sRGB). Each look has its own speed colour map, chosen to stay clear of the
# food colour.
COMMON = {
    "blob_radius": 0.7,
    "food_radius": 0.22,
    "hop_height": 0.25,
    "wall_height": 1.6,
    "wall_thickness": 0.6,
    "min_frames_per_day_cycle": 45,
    "eye_white": (0.95, 0.95, 0.95),
    "pupil": (0.01, 0.01, 0.01),
}
STYLES = {
    # Clay creatures on a tabletop board, warm studio light, miniature depth of field.
    "diorama": {
        **COMMON,
        "kind": "diorama",
        "speed_stops": ["#4f7cff", "#a46cff", "#ff6fa8", "#ff8a5c"],
        "food": (0.20, 0.75, 0.12),
        "food_emission": 0.0,
        "board": (0.62, 0.56, 0.46),
        "wood_dark": (0.16, 0.08, 0.035),
        "wood_light": (0.36, 0.20, 0.09),
        "night_sky": (0.020, 0.018, 0.030),
        "day_sky": (0.55, 0.50, 0.44),
        "dusk_sky": (0.45, 0.22, 0.12),
        "sun_max": 3.2,
        "fill_max": 3.0,
        "lens": 50,
        "fstop": 0.35,
    },
    # Dark glossy grid, glowing creatures and food, synthwave night.
    "neon": {
        **COMMON,
        "kind": "neon",
        "speed_stops": ["#18e0ff", "#6a5cff", "#d43cff", "#ff2e88"],
        "food": (0.35, 1.0, 0.10),
        "food_emission": 6.0,
        "grid": (0.0, 0.55, 1.0),
        "night_sky": (0.004, 0.002, 0.012),
        "day_sky": (0.030, 0.012, 0.060),
        "dusk_sky": (0.060, 0.008, 0.040),
        "sun_max": 0.6,
        "fill_max": 0.35,
        "lens": 28,
        "fstop": None,
    },
    # Natural daylight with a physical sky, soil and grass, stone walls, telephoto lens.
    "documentary": {
        **COMMON,
        "kind": "documentary",
        "speed_stops": ["#4a6fa5", "#8c7fa8", "#c98a6b", "#c4462d"],
        "food": (0.95, 0.70, 0.05),
        "food_emission": 0.0,
        "soil": (0.10, 0.065, 0.035),
        "grass": (0.07, 0.13, 0.025),
        "stone": (0.20, 0.19, 0.17),
        "night_sky": (0.002, 0.003, 0.008),
        "day_sky": (0.0, 0.0, 0.0),
        "dusk_sky": (0.0, 0.0, 0.0),
        "sun_max": 2.6,
        "fill_max": 0.6,
        "lens": 70,
        "fstop": 4.0,
    },
}
STYLE = dict(STYLES["neon"])


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=None, help="Override the plan's sample count.")
    ap.add_argument("--scale", type=int, default=100, help="Resolution percentage, for quick previews.")
    ap.add_argument("--max-frames", type=int, default=None, help="Only render the first N frames.")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--style", default=None, help="Override the plan's look: diorama, neon or documentary.")
    ap.add_argument("--frames", default=None, help="Comma-separated frame numbers to render as stills, e.g. 1,120,300.")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- data
class Run:
    """Minimal reader for simchan's FrameData .npz (kept independent of simchan on purpose)."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.frame_day = z["frame_day"]
        self.frame_time = z["frame_time"]
        self.groups: dict[str, dict[str, np.ndarray]] = {}
        for key in z.files:
            if "/" in key and not key.startswith("series/"):
                g, c = key.split("/", 1)
                self.groups.setdefault(g, {})[c] = z[key]

    def frame(self, group: str, i: int) -> dict[str, np.ndarray]:
        g = self.groups[group]
        a, b = g["offsets"][i], g["offsets"][i + 1]
        return {k: v[a:b] for k, v in g.items() if k != "offsets"}


def srgb_to_linear(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def speed_color(v: float, lo: float, hi: float) -> tuple[float, float, float, float]:
    stops = [srgb_to_linear(c) for c in STYLE["speed_stops"]]
    t = 0.0 if hi <= lo else min(max((v - lo) / (hi - lo), 0.0), 1.0)
    x = t * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    f = x - i
    c = [stops[i][k] * (1 - f) + stops[i + 1][k] * f for k in range(3)]
    return (c[0], c[1], c[2], 1.0)


# ----------------------------------------------------------------------------- scene setup
def material(
    name: str,
    color,
    *,
    emission: float = 0.0,
    roughness: float = 0.5,
    use_object_color: bool = False,
    object_color_emission: float = 0.0,
    subsurface: float = 0.0,
    coat: float = 0.0,
    sheen: float = 0.0,
):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Subsurface Weight"].default_value = subsurface
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Sheen Weight"].default_value = sheen
    if emission > 0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    if use_object_color:
        info = nt.nodes.new("ShaderNodeObjectInfo")
        if object_color_emission > 0:
            nt.links.new(info.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = object_color_emission
            bsdf.inputs["Base Color"].default_value = (0.02, 0.02, 0.03, 1.0)
        else:
            nt.links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def blob_material():
    kind = STYLE["kind"]
    if kind == "diorama":
        return material("blob", (1, 1, 1), roughness=0.7, use_object_color=True, subsurface=0.08)
    if kind == "neon":
        return material("blob", (1, 1, 1), roughness=0.25, use_object_color=True, object_color_emission=2.2, coat=0.6)
    return material("blob", (1, 1, 1), roughness=0.55, use_object_color=True, subsurface=0.12, sheen=0.5)


def procedural(name: str, build) -> bpy.types.Material:
    """A material whose node tree is built by `build(nodes, links, bsdf)`."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    build(nt.nodes, nt.links, nt.nodes["Principled BSDF"])
    return m


def _ramp(nodes, links, fac_socket, c0, c1):
    r = nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color = (*c0, 1)
    r.color_ramp.elements[1].color = (*c1, 1)
    links.new(fac_socket, r.inputs["Fac"])
    return r.outputs["Color"]


def wood_material(name: str, scale: float):
    def build(nodes, links, bsdf):
        tc = nodes.new("ShaderNodeTexCoord")
        wave = nodes.new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = scale
        wave.inputs["Distortion"].default_value = 6.0
        wave.inputs["Detail"].default_value = 3.0
        links.new(tc.outputs["Object"], wave.inputs["Vector"])
        col = _ramp(nodes, links, wave.outputs["Fac"], STYLE["wood_dark"], STYLE["wood_light"])
        links.new(col, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Coat Weight"].default_value = 0.3

    return procedural(name, build)


def grid_material(name: str, base, spacing: float, line: float, strength: float):
    """Glossy dark surface with glowing grid lines every `spacing` units."""

    def build(nodes, links, bsdf):
        tc = nodes.new("ShaderNodeTexCoord")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(tc.outputs["Object"], sep.inputs["Vector"])
        masks = []
        for axis in ("X", "Y"):
            m = nodes.new("ShaderNodeMath")
            m.operation = "PINGPONG"
            m.inputs[1].default_value = spacing / 2
            links.new(sep.outputs[axis], m.inputs[0])
            lt = nodes.new("ShaderNodeMath")
            lt.operation = "LESS_THAN"
            lt.inputs[1].default_value = line
            links.new(m.outputs[0], lt.inputs[0])
            masks.append(lt.outputs[0])
        mx = nodes.new("ShaderNodeMath")
        mx.operation = "MAXIMUM"
        links.new(masks[0], mx.inputs[0])
        links.new(masks[1], mx.inputs[1])
        em = nodes.new("ShaderNodeMath")
        em.operation = "MULTIPLY"
        em.inputs[1].default_value = strength
        links.new(mx.outputs[0], em.inputs[0])
        bsdf.inputs["Base Color"].default_value = (*base, 1)
        bsdf.inputs["Roughness"].default_value = 0.18
        bsdf.inputs["Emission Color"].default_value = (*STYLE["grid"], 1)
        links.new(em.outputs[0], bsdf.inputs["Emission Strength"])

    return procedural(name, build)


def ground_material(name: str, c0, c1, scale: float, bump: float, roughness: float):
    """Natural ground: two colours mixed by noise, with bump."""

    def build(nodes, links, bsdf):
        tc = nodes.new("ShaderNodeTexCoord")
        noise_ = nodes.new("ShaderNodeTexNoise")
        noise_.inputs["Scale"].default_value = scale
        noise_.inputs["Detail"].default_value = 8.0
        noise_.inputs["Roughness"].default_value = 0.6
        links.new(tc.outputs["Object"], noise_.inputs["Vector"])
        col = _ramp(nodes, links, noise_.outputs["Fac"], c0, c1)
        links.new(col, bsdf.inputs["Base Color"])
        fine = nodes.new("ShaderNodeTexNoise")
        fine.inputs["Scale"].default_value = scale * 20
        links.new(tc.outputs["Object"], fine.inputs["Vector"])
        b = nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = bump
        links.new(fine.outputs["Fac"], b.inputs["Height"])
        links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Roughness"].default_value = roughness

    return procedural(name, build)


def build_blob_mesh() -> bpy.types.Mesh:
    """One shared mesh: a squashed sphere body plus two eyes facing +X."""
    r = STYLE["blob_radius"]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r, location=(0, 0, r * 0.85))
    body = bpy.context.active_object
    body.scale = (1.0, 1.0, 0.85)
    bpy.ops.object.shade_smooth()
    body.data.materials.append(blob_material())
    parts = [body]
    for side in (-1, 1):
        y = side * r * 0.38
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=r * 0.24, location=(r * 0.78, y, r * 1.15))
        eye = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        eye.data.materials.append(bpy.data.materials.get("eye") or material("eye", STYLE["eye_white"], roughness=0.2))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=r * 0.12, location=(r * 0.97, y, r * 1.17))
        pupil = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        pupil.data.materials.append(bpy.data.materials.get("pupil") or material("pupil", STYLE["pupil"], roughness=0.1))
        parts += [eye, pupil]
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mesh = body.data
    mesh.name = "blob_mesh"
    bpy.data.objects.remove(body)
    return mesh


def build_world(L: float) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    kind = STYLE["kind"]
    if kind == "documentary":
        nodes, links = world.node_tree.nodes, world.node_tree.links
        sky = nodes.new("ShaderNodeTexSky")
        sky.name = "sky"
        sky.sky_type = "MULTIPLE_SCATTERING"
        links.new(sky.outputs["Color"], nodes["Background"].inputs["Color"])
        nodes["Background"].inputs["Strength"].default_value = 0.25

    h, t = STYLE["wall_height"], STYLE["wall_thickness"]
    if kind == "diorama":
        ground_mat = wood_material("table", 0.35)
        arena_mat = material("board", STYLE["board"], roughness=0.85)
        wall_mat = wood_material("rail", 0.3)
        edge_mat = None
    elif kind == "neon":
        ground_mat = grid_material("floor", (0.004, 0.004, 0.008), 10.0, 0.06, 1.2)
        arena_mat = grid_material("arena", (0.006, 0.006, 0.012), 5.0, 0.04, 3.0)
        wall_mat = material("wall", (0.01, 0.01, 0.02), roughness=0.2)
        edge_mat = material("edge", (1.0, 0.18, 0.62), emission=4.0)
    else:
        ground_mat = ground_material("meadow", STYLE["grass"], (0.11, 0.17, 0.04), 0.08, 0.3, 0.9)
        arena_mat = ground_material("soil", STYLE["soil"], (0.16, 0.12, 0.07), 0.25, 0.5, 0.95)
        wall_mat = ground_material("stone", STYLE["stone"], (0.32, 0.30, 0.27), 1.5, 0.8, 0.85)
        edge_mat = None

    bpy.ops.mesh.primitive_plane_add(size=L * 8, location=(0, 0, -0.02))
    bpy.context.active_object.data.materials.append(ground_mat)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.06))
    arena = bpy.context.active_object
    arena.scale = (L, L, 0.12)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = arena.modifiers.new("bevel", "BEVEL")
    bev.width = 0.3
    bev.segments = 3
    arena.data.materials.append(arena_mat)

    # Solid walls: the sim bounces creatures off x, y = 0 and L. The wall's inner
    # face sits exactly on that line.
    for x, y, sx, sy in [
        (0, L / 2 + t / 2, L + 2 * t, t),
        (0, -L / 2 - t / 2, L + 2 * t, t),
        (L / 2 + t / 2, 0, t, L),
        (-L / 2 - t / 2, 0, t, L),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, h / 2))
        w = bpy.context.active_object
        w.scale = (sx, sy, h)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        b = w.modifiers.new("bevel", "BEVEL")
        b.width = 0.12
        b.segments = 2
        w.data.materials.append(wall_mat)
        if edge_mat is not None:
            bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, h + 0.03))
            e = bpy.context.active_object
            e.scale = (sx, sy, 0.06)
            e.data.materials.append(edge_mat)

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 50))
    sun = bpy.context.active_object
    sun.name = "sun"
    sun.data.angle = math.radians(3 if kind == "documentary" else 8)
    bpy.ops.object.light_add(type="AREA", location=(-L * 0.6, -L * 0.6, L * 0.5))
    fill = bpy.context.active_object
    fill.name = "skyfill"
    fill.data.size = L * 0.5
    fill.rotation_euler = (math.radians(55), 0, math.radians(-45))


def _lerp(a, b, f):
    return tuple(x * (1 - f) + y * f for x, y in zip(a, b))


def sky_at(phase: float) -> dict:
    """Lighting for a moment of the sim day; phase 0 = dawn, 0.5 = noon, 1 = dusk.

    The sim's day is daylight only (creatures forage dawn to dusk), so the sun
    rises at phase 0 and sets at phase 1. Brightness goes to night level at
    both ends, which makes the cut from one day's dusk to the next dawn seamless
    and turns a time-lapse into a visible day/night rhythm.
    """
    phase = min(max(phase, 0.0), 1.0)
    height = math.sin(math.pi * phase)  # 0 at dawn/dusk, 1 at noon
    elevation = math.radians(4 + 58 * height)
    azimuth = math.radians(-100 + 200 * phase)  # east to west across the arena
    warm = max(0.0, 1.0 - 2.5 * height)  # orange near the horizon
    sun_color = _lerp((1.0, 0.97, 0.92), (1.0, 0.55, 0.25), warm)
    day = height ** 0.6
    return {
        "rotation": (math.pi / 2 - elevation, 0.0, azimuth + math.pi / 2),
        "sun_energy": 0.12 + STYLE["sun_max"] * day,
        "elevation": elevation,
        "azimuth": azimuth,
        "sun_color": sun_color,
        "sky_color": _lerp(STYLE["night_sky"], _lerp(STYLE["day_sky"], STYLE["dusk_sky"], warm), day),
        "fill_energy": STYLE["fill_max"] * (0.3 + 0.7 * day),
        "fill_color": _lerp((0.45, 0.55, 1.0), (0.75, 0.82, 1.0), day),
    }


def animate_sky(run: Run, scene_plan: dict, n_frames: int, L: float) -> None:
    sun = bpy.data.objects["sun"]
    fill = bpy.data.objects["skyfill"]
    bg = bpy.context.scene.world.node_tree.nodes["Background"]
    sky_tex = bpy.context.scene.world.node_tree.nodes.get("sky")
    day_length = float(run.meta.get("day_length") or run.meta["params"]["day_length"])
    frames = scene_plan["sim_frames"][:n_frames]
    days_shown = len({int(run.frame_day[int(round(f))]) for f in frames})
    # Below this many video frames per sim day a lighting cycle would strobe, so
    # hold a fixed morning light and leave time-keeping to the overlay clock.
    cycle = len(frames) / max(days_shown, 1) >= STYLE["min_frames_per_day_cycle"]
    for fi, f in enumerate(frames, start=1):
        i = int(round(f))
        sky = sky_at(float(run.frame_time[i]) / day_length if cycle else 0.35)
        sun.rotation_euler = sky["rotation"]
        sun.data.energy = sky["sun_energy"]
        sun.data.color = sky["sun_color"]
        fill.data.energy = sky["fill_energy"] * L * L
        fill.data.color = sky["fill_color"]
        if sky_tex is not None:
            sky_tex.sun_elevation = sky["elevation"]
            sky_tex.sun_rotation = sky["azimuth"] % (2 * math.pi)
            sky_tex.keyframe_insert("sun_elevation", frame=fi)
            sky_tex.keyframe_insert("sun_rotation", frame=fi)
            bg.inputs["Strength"].default_value = 0.01 + 0.06 * math.sin(max(sky["elevation"], 0.0))
            bg.inputs["Strength"].keyframe_insert("default_value", frame=fi)
            continue
        bg.inputs["Color"].default_value = (*sky["sky_color"], 1.0)
        sun.keyframe_insert("rotation_euler", frame=fi)
        sun.data.keyframe_insert("energy", frame=fi)
        sun.data.keyframe_insert("color", frame=fi)
        fill.data.keyframe_insert("energy", frame=fi)
        fill.data.keyframe_insert("color", frame=fi)
        bg.inputs["Color"].keyframe_insert("default_value", frame=fi)


def setup_render(plan: dict, args: argparse.Namespace, n_frames: int, out: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if plan["engine"] == "cycles" else "BLENDER_EEVEE_NEXT"
    w, h = plan["resolution"]
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = args.scale
    scene.render.fps = plan["fps"]
    scene.frame_start, scene.frame_end = 1, n_frames
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out / "frame_")
    scene.render.use_overwrite = False  # resume: frames already on disk are skipped
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = args.samples or plan["samples"]
        scene.cycles.use_denoising = True
        # Short light paths: the scene is matte and glossy surfaces under one sun, so
        # deep bounces add render time without visible change.
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 4
        scene.cycles.volume_bounces = 0
        scene.cycles.sample_clamp_indirect = 5.0
        scene.render.use_persistent_data = True  # keep the BVH between frames of an animation
        scene.cycles.device = "CPU"
        if args.device == "auto":
            enable_gpu(scene)
        print(f"[simchan] cycles device: {scene.cycles.device}", flush=True)


def enable_gpu(scene) -> None:
    """Use the best available GPU backend (OptiX for RTX cards), else stay on CPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return


# ----------------------------------------------------------------------------- animation
def animate(run: Run, plan: dict, scene_plan: dict, n_frames: int, L: float) -> None:
    sim_frames = scene_plan["sim_frames"][:n_frames]
    lo, hi = plan["color_range"]
    color_by = scene_plan["color_by"]
    half = L / 2

    def interp_agents(f: float) -> dict[int, tuple]:
        """Agent state at fractional sim frame f: lerp between neighbouring frames of the same day."""
        i0 = int(math.floor(f))
        i1 = min(i0 + 1, len(run.frame_day) - 1)
        a = f - i0
        A, B = run.frame("agent", i0), run.frame("agent", i1)
        out = {}
        b_index = {int(k): j for j, k in enumerate(B["id"])}
        same_day = run.frame_day[i0] == run.frame_day[i1]
        for j, k in enumerate(A["id"]):
            x, y, hd = float(A["x"][j]), float(A["y"][j]), float(A["heading"][j])
            jb = b_index.get(int(k))
            if a > 0 and jb is not None and same_day:
                dh = (float(B["heading"][jb]) - hd + math.pi) % (2 * math.pi) - math.pi
                x = x + a * (float(B["x"][jb]) - x)
                y = y + a * (float(B["y"][jb]) - y)
                hd = hd + a * dh
            out[int(k)] = (x - half, y - half, hd, float(A["speed"][j]), int(A["active"][j]))
        return out

    states = [interp_agents(f) for f in sim_frames]
    ids = sorted({k for s in states for k in s})
    mesh = bpy.data.meshes["blob_mesh"]
    hop = STYLE["hop_height"]

    for k in ids:
        obj = bpy.data.objects.new(f"blob_{k}", mesh)
        bpy.context.scene.collection.objects.link(obj)
        first = next(s[k] for s in states if k in s)
        obj.color = speed_color(first[3], lo, hi) if color_by == "speed" else (0.8, 0.8, 0.85, 1.0)
        dist = 0.0
        prev = None
        for fi, s in enumerate(states, start=1):
            if k not in s:
                obj.scale = (0.0, 0.0, 0.0)
                obj.keyframe_insert("scale", frame=fi)
                prev = None
                continue
            x, y, hd, v, active = s[k]
            if prev is not None:
                step = math.hypot(x - prev[0], y - prev[1])
                dist += step
            prev = (x, y)
            z = hop * abs(math.sin(dist * 1.6)) if active else 0.0
            obj.location = (x, y, z)
            obj.rotation_euler = (0.0, 0.0, hd)
            obj.scale = (1.0, 1.0, 1.0) if active else (1.1, 1.1, 0.6)
            for path in ("location", "rotation_euler", "scale"):
                obj.keyframe_insert(path, frame=fi)

    # Food: one object per row of the daily food table. Each dawn the slot moves
    # to that day's spawn point; when eaten it shrinks away; at dusk leftovers rot.
    food_mat = material("food", STYLE["food"], emission=STYLE["food_emission"], roughness=0.35, subsurface=0.1)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=STYLE["food_radius"])
    proto = bpy.context.active_object
    proto.data.materials.append(food_mat)
    food_mesh = proto.data
    bpy.data.objects.remove(proto)
    nearest = [int(round(f)) for f in sim_frames]
    n_slots = len(run.frame("food", nearest[0])["id"])
    slots = [bpy.data.objects.new(f"food_{j}", food_mesh) for j in range(n_slots)]
    for o in slots:
        bpy.context.scene.collection.objects.link(o)
    last = [None] * n_slots  # (id, alive) last keyed per slot
    for fi, sf in enumerate(nearest, start=1):
        F = run.frame("food", sf)
        for j, o in enumerate(slots):
            state = (int(F["id"][j]), int(F["alive"][j]))
            if state == last[j]:
                continue
            if last[j] is None or state[0] != last[j][0]:
                o.location = (float(F["x"][j]) - half, float(F["y"][j]) - half, STYLE["food_radius"])
                o.keyframe_insert("location", frame=fi)
            o.scale = (1.0, 1.0, 1.0) if state[1] else (0.0, 0.0, 0.0)
            o.keyframe_insert("scale", frame=fi)
            last[j] = state
    for o in slots:
        if o.animation_data and o.animation_data.action:
            set_constant(o)


def set_constant(obj) -> None:
    """Make food appear, vanish and move in steps, not slides (handles Blender 4.x and 5.x actions)."""
    action = obj.animation_data.action
    curves = []
    if hasattr(action, "fcurves"):
        curves = list(action.fcurves)
    else:  # Blender 5 layered actions
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    curves += list(bag.fcurves)
    for fc in curves:
        if fc.data_path in ("location", "scale"):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def animate_camera(plan: dict, scene_plan: dict, n_frames: int, L: float) -> None:
    cam_spec = scene_plan["camera"]
    preset = cam_spec["preset"]
    default_dist = {"overview": 1.6 * L, "orbit": 1.45 * L, "closeup": 0.4 * L, "follow": 0.3 * L}[preset]
    # Longer lenses stand further back to frame the same area.
    lens_scale = STYLE["lens"] / 35.0
    dist = (cam_spec.get("distance") or default_dist) * lens_scale
    elev = math.radians(cam_spec["height_deg"])
    orbit = math.radians(cam_spec["orbit_deg"])
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = STYLE["lens"]
    if STYLE["fstop"]:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_object = None
        cam_data.dof.aperture_fstop = STYLE["fstop"]
    cam_data.clip_end = L * 20
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    target = bpy.data.objects.new("cam_target", None)
    bpy.context.scene.collection.objects.link(target)
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    az0 = math.radians(-60)
    for fi in range(1, n_frames + 1):
        t = 0.0 if n_frames == 1 else (fi - 1) / (n_frames - 1)
        ease = t * t * (3 - 2 * t)
        az = az0 + orbit * ease
        cam.location = (
            dist * math.cos(elev) * math.cos(az),
            dist * math.cos(elev) * math.sin(az),
            dist * math.sin(elev),
        )
        cam.keyframe_insert("location", frame=fi)
        if STYLE["fstop"]:
            cam_data.dof.focus_distance = dist
            cam_data.dof.keyframe_insert("focus_distance", frame=fi)
    if preset == "follow":
        # Lock onto the followed creature by parenting the target to its object.
        follow = bpy.data.objects.get(f"blob_{cam_spec['follow_id']}")
        if follow is not None:
            c = target.constraints.new("COPY_LOCATION")
            c.target = follow


def main() -> None:
    args = parse_args()
    plan = json.loads(Path(args.plan).read_text())
    scene_plan = next((s for s in plan["scenes"] if s["id"] == args.scene), None)
    if scene_plan is None:
        raise SystemExit(f"scene {args.scene!r} not in plan; scenes: {[s['id'] for s in plan['scenes']]}")
    n_frames = len(scene_plan["sim_frames"])
    if args.max_frames:
        n_frames = min(n_frames, args.max_frames)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    style = args.style or plan.get("style") or "neon"
    STYLE.clear()
    STYLE.update(STYLES.get(style, STYLES["neon"]))
    print(f"[simchan] style: {STYLE['kind']}", flush=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    run = Run(plan["data_path"])
    L = float(run.meta["params"]["arena_size"])
    build_world(L)
    build_blob_mesh()
    animate(run, plan, scene_plan, n_frames, L)
    animate_camera(plan, scene_plan, n_frames, L)
    animate_sky(run, scene_plan, n_frames, L)
    setup_render(plan, args, n_frames, out)
    print(f"[simchan] rendering scene {args.scene}: {n_frames} frames -> {out}", flush=True)
    if args.frames:
        scene = bpy.context.scene
        for f in [int(x) for x in args.frames.split(",")]:
            scene.frame_set(f)
            scene.render.filepath = str(out / f"frame_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
    else:
        bpy.ops.render.render(animation=True)
    print("[simchan] done", flush=True)


if __name__ == "__main__":
    main()
