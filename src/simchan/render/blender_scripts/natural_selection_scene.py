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

# ----------------------------------------------------------------------------- style
STYLE = {
    "background": (0.012, 0.018, 0.035),
    "ground": (0.010, 0.013, 0.020),
    "arena": (0.030, 0.040, 0.058),
    "arena_edge": (0.25, 0.55, 0.95),
    "wall": (0.05, 0.06, 0.08),
    "wall_height": 1.6,
    "wall_thickness": 0.6,
    "min_frames_per_day_cycle": 45,
    "night_sky": (0.008, 0.012, 0.035),
    "day_sky": (0.035, 0.055, 0.10),
    "dusk_sky": (0.09, 0.04, 0.03),
    "food": (0.10, 0.85, 0.25),
    "eye_white": (0.95, 0.95, 0.95),
    "pupil": (0.01, 0.01, 0.01),
    # Speed colormap, slow -> fast, as sRGB hex. Blue -> violet -> pink -> orange stays
    # saturated the whole way and avoids green, which is the food colour.
    "speed_stops": ["#2d6bff", "#8a4dff", "#ff3d8b", "#ff7a1a"],
    "blob_radius": 0.7,
    "food_radius": 0.22,
    "hop_height": 0.25,
}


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
def material(name: str, color, *, emission: float = 0.0, roughness: float = 0.5, use_object_color: bool = False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if emission > 0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    if use_object_color:
        info = nt.nodes.new("ShaderNodeObjectInfo")
        nt.links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Coat Weight"].default_value = 0.25
    return m


def build_blob_mesh() -> bpy.types.Mesh:
    """One shared mesh: a squashed sphere body plus two eyes facing +X."""
    r = STYLE["blob_radius"]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r, location=(0, 0, r * 0.85))
    body = bpy.context.active_object
    body.scale = (1.0, 1.0, 0.85)
    bpy.ops.object.shade_smooth()
    body.data.materials.append(material("blob", (1, 1, 1), roughness=0.35, use_object_color=True))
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
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*STYLE["background"], 1.0)
    bg.inputs["Strength"].default_value = 1.0

    bpy.ops.mesh.primitive_plane_add(size=L * 6, location=(0, 0, -0.02))
    bpy.context.active_object.data.materials.append(material("ground", STYLE["ground"], roughness=0.9))

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.06))
    arena = bpy.context.active_object
    arena.scale = (L, L, 0.12)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bev = arena.modifiers.new("bevel", "BEVEL")
    bev.width = 0.3
    bev.segments = 3
    arena.data.materials.append(material("arena", STYLE["arena"], roughness=0.7))

    # Solid walls: the sim bounces creatures off x, y = 0 and L. The wall's inner
    # face sits exactly on that line; a thin glowing strip on top reads at night.
    wall_mat = material("wall", STYLE["wall"], roughness=0.6)
    edge_mat = material("edge", STYLE["arena_edge"], emission=2.0)
    h, t = STYLE["wall_height"], STYLE["wall_thickness"]
    for x, y, sx, sy in [
        (0, L / 2 + t / 2, L + 2 * t, t),
        (0, -L / 2 - t / 2, L + 2 * t, t),
        (L / 2 + t / 2, 0, t, L),
        (-L / 2 - t / 2, 0, t, L),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, h / 2))
        w = bpy.context.active_object
        w.scale = (sx, sy, h)
        w.data.materials.append(wall_mat)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, h + 0.03))
        e = bpy.context.active_object
        e.scale = (sx, sy, 0.06)
        e.data.materials.append(edge_mat)

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 50))
    sun = bpy.context.active_object
    sun.name = "sun"
    sun.data.angle = math.radians(6)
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
        "sun_energy": 0.12 + 2.3 * day,
        "sun_color": sun_color,
        "sky_color": _lerp(STYLE["night_sky"], _lerp(STYLE["day_sky"], STYLE["dusk_sky"], warm), day),
        "fill_energy": 0.9 + 2.1 * day,
        "fill_color": _lerp((0.45, 0.55, 1.0), (0.75, 0.82, 1.0), day),
    }


def animate_sky(run: Run, scene_plan: dict, n_frames: int, L: float) -> None:
    sun = bpy.data.objects["sun"]
    fill = bpy.data.objects["skyfill"]
    bg = bpy.context.scene.world.node_tree.nodes["Background"]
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
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = args.samples or plan["samples"]
        scene.cycles.use_denoising = True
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
    food_mat = material("food", STYLE["food"], emission=1.2, roughness=0.3)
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
    dist = cam_spec.get("distance") or default_dist
    elev = math.radians(cam_spec["height_deg"])
    orbit = math.radians(cam_spec["orbit_deg"])
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 35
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
