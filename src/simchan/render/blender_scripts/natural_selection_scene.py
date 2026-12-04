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
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- data
class Run:
    """Minimal reader for simchan's FrameData .npz (kept independent of simchan on purpose)."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.frame_day = z["frame_day"]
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

    # Thin glowing border so the arena edge reads clearly.
    edge_mat = material("edge", STYLE["arena_edge"], emission=3.0)
    for x, y, sx, sy in [(0, L / 2, L, 0.15), (0, -L / 2, L, 0.15), (L / 2, 0, 0.15, L), (-L / 2, 0, 0.15, L)]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, 0.02))
        e = bpy.context.active_object
        e.scale = (sx, sy, 0.05)
        e.data.materials.append(edge_mat)

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 50))
    sun = bpy.context.active_object
    sun.data.energy = 2.2
    sun.data.angle = math.radians(8)
    sun.rotation_euler = (math.radians(40), math.radians(10), math.radians(35))
    bpy.ops.object.light_add(type="AREA", location=(-L * 0.6, -L * 0.6, L * 0.5))
    fill = bpy.context.active_object
    fill.data.energy = 3.0 * L * L
    fill.data.size = L * 0.5
    fill.data.color = (0.6, 0.75, 1.0)
    fill.rotation_euler = (math.radians(55), 0, math.radians(-45))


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
        """Agent state at fractional sim frame f: wrap-aware lerp between neighbouring frames."""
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
                dx = (float(B["x"][jb]) - x + half) % L - half
                dy = (float(B["y"][jb]) - y + half) % L - half
                dh = (float(B["heading"][jb]) - hd + math.pi) % (2 * math.pi) - math.pi
                x, y, hd = (x + a * dx) % L, (y + a * dy) % L, hd + a * dh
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
                step = math.hypot((x - prev[0] + half) % L - half, (y - prev[1] + half) % L - half)
                dist += step
            prev = (x, y)
            z = hop * abs(math.sin(dist * 1.6)) if active else 0.0
            obj.location = (x, y, z)
            obj.rotation_euler = (0.0, 0.0, hd)
            obj.scale = (1.0, 1.0, 1.0) if active else (1.1, 1.1, 0.6)
            for path in ("location", "rotation_euler", "scale"):
                obj.keyframe_insert(path, frame=fi)

    # Food: one object per food slot; it teleports (with a pop-in) when eaten and respawned.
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
    # Collect, per slot, the video frames where its food item changes (eaten and respawned).
    changes: list[list[tuple[int, float, float]]] = [[] for _ in range(n_slots)]
    last_id = [None] * n_slots
    for fi, sf in enumerate(nearest, start=1):
        F = run.frame("food", sf)
        for j in range(n_slots):
            fid = int(F["id"][j])
            if fid != last_id[j]:
                changes[j].append((fi, float(F["x"][j]) - half, float(F["y"][j]) - half))
                last_id[j] = fid
    for o, ch in zip(slots, changes):
        for c, (fi, x, y) in enumerate(ch):
            o.location = (x, y, STYLE["food_radius"])
            o.keyframe_insert("location", frame=fi)
            nxt = ch[c + 1][0] if c + 1 < len(ch) else fi + 1000
            grow = min(4, (nxt - fi) // 2)
            # Pop in after a respawn, unless the next respawn is too soon to see it
            # (fast time-lapse), in which case the food just jumps.
            if c > 0 and grow >= 1:
                o.scale = (0.0, 0.0, 0.0)
                o.keyframe_insert("scale", frame=fi)
            o.scale = (1.0, 1.0, 1.0)
            o.keyframe_insert("scale", frame=fi + (grow if c > 0 and grow >= 1 else 0))
    for o in slots:
        if o.animation_data and o.animation_data.action:
            set_constant_location(o)


def set_constant_location(obj) -> None:
    """Teleport food instead of sliding it between spawn points (handles Blender 4.x and 5.x actions)."""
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
        if fc.data_path == "location":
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
    setup_render(plan, args, n_frames, out)
    print(f"[simchan] rendering scene {args.scene}: {n_frames} frames -> {out}", flush=True)
    bpy.ops.render.render(animation=True)
    print("[simchan] done", flush=True)


if __name__ == "__main__":
    main()
