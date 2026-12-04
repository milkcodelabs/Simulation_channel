"""Command line entry point: ``simchan <command>``.

Every step reads and writes files in one run folder (``runs/<spec id>/`` by
default), so any step can be rerun alone or on another machine:

    runs/<id>/sim.npz            simulate
    runs/<id>/plan.json          plan
    runs/<id>/frames/<scene>/    render
    runs/<id>/video.mp4          encode
    runs/<id>/approved.json      approve (human review gate)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from simchan import sims
from simchan.framedata import FrameData
from simchan.spec import SpecError, load_spec
from simchan.spec.schema import VideoSpec
from simchan.timeline import RenderPlan, ScenePlan, build_plan


def _run_dir(args, spec: VideoSpec) -> Path:
    return Path(args.runs) / spec.id


def cmd_validate(args) -> int:
    try:
        spec, params = load_spec(args.spec)
    except SpecError as e:
        print(f"INVALID {args.spec}\n{e}", file=sys.stderr)
        return 1
    n_scenes = len(spec.scenes())
    print(f"OK {spec.id}: sim {spec.sim.name}, {len(spec.beats)} beats, {n_scenes} scenes")
    return 0


def cmd_schema(args) -> int:
    """Print the JSON Schema of the spec and of every sim's params: the reference the AI writes against."""
    out = {"video_spec": VideoSpec.model_json_schema(), "sims": {}}
    for name in sims.names():
        e = sims.get(name)
        out["sims"][name] = {
            "description": e.description,
            "params": e.params_model.model_json_schema(),
            "series": list(e.series),
        }
    print(json.dumps(out, indent=1))
    return 0


def cmd_simulate(args) -> int:
    spec, params = load_spec(args.spec)
    out = _run_dir(args, spec) / "sim.npz"
    data = sims.get(spec.sim.name).run(params, spec.sim.seed)
    data.save(out)
    print(f"wrote {out} ({data.n_frames} frames)")
    return 0


def cmd_plan(args) -> int:
    spec, _ = load_spec(args.spec)
    run = _run_dir(args, spec)
    data = FrameData.load(run / "sim.npz")
    plan = build_plan(spec, data, run / "sim.npz")
    plan.save(run / "plan.json")
    for s in plan.scenes:
        print(f"  {s.id:<16} {s.duration:6.1f}s  {len(s.sim_frames):5d} frames")
    print(f"wrote {run / 'plan.json'}: {plan.total_frames} frames, {plan.total_frames / plan.fps:.1f}s")
    return 0


def _load_plan(path: Path) -> RenderPlan:
    raw = json.loads(path.read_text())
    raw["scenes"] = [ScenePlan(**s) for s in raw["scenes"]]
    return RenderPlan(**raw)


def cmd_render(args) -> int:
    from simchan.render import render_scene

    spec, _ = load_spec(args.spec)
    run = _run_dir(args, spec)
    plan_path = run / "plan.json"
    plan = _load_plan(plan_path)
    script = sims.get(spec.sim.name).render_script
    scene_ids = args.scene or [s.id for s in plan.scenes]
    for sid in scene_ids:
        render_scene(
            plan_path, plan, sid, run / "frames", script,
            scale=args.scale, samples=args.samples, max_frames=args.max_frames, cpu_only=args.cpu,
        )
    return 0


def cmd_encode(args) -> int:
    from simchan.assemble import frames_to_mp4

    spec, _ = load_spec(args.spec)
    run = _run_dir(args, spec)
    plan = _load_plan(run / "plan.json")
    dirs = [run / "frames" / s.id for s in plan.scenes if (run / "frames" / s.id).exists()]
    out = frames_to_mp4(dirs, plan.fps, run / "video.mp4")
    print(f"wrote {out}")
    return 0


def cmd_make(args) -> int:
    """Everything from spec to video.mp4 for one style; reuses whatever is already done.

    Shared by all styles: runs/<id>/sim.npz and runs/<id>/voice/.
    Per style: runs/<id>/<style>/plan.json, frames/, video.mp4, video.srt.
    """
    import dataclasses

    from simchan import voice as vo
    from simchan.assemble.video import assemble
    from simchan.render import render_scene

    spec, params = load_spec(args.spec)
    run = _run_dir(args, spec)
    style = args.style or spec.render.style
    spec = spec.model_copy(update={"render": spec.render.model_copy(update={"style": style})})
    if args.samples:
        spec.render.samples = args.samples

    sim_path = run / "sim.npz"
    if not sim_path.exists():
        sims.get(spec.sim.name).run(params, spec.sim.seed).save(sim_path)
    data = FrameData.load(sim_path)

    voice_dir = run / "voice"
    voice = vo.load(voice_dir) if (voice_dir / "voice.json").exists() else {}
    if [" ".join(c.text for c in voice[b.id].captions) if b.id in voice else None for b in spec.beats] != [
        " ".join(vo.split_sentences(b.narration)) for b in spec.beats
    ]:
        voice = vo.synthesize(spec, voice_dir)  # narration changed since the last run

    out = run / style
    plan = build_plan(spec, data, sim_path, {b: a.duration for b, a in voice.items()})
    plan = dataclasses.replace(plan, render_scale=args.scale)
    plan_path = plan.save(out / "plan.json")
    print(f"[{style}] {plan.total_frames} frames, {plan.total_frames / plan.fps:.1f}s")

    script = sims.get(spec.sim.name).render_script
    for sc in plan.scenes:
        target = out / "frames" / sc.id
        done = len(list(target.glob("frame_*.png"))) if target.exists() else 0
        if done >= len(sc.sim_frames):
            continue
        print(f"[{style}] render {sc.id} ({len(sc.sim_frames)} frames)", flush=True)
        render_scene(plan_path, plan, sc.id, out / "frames", script,
                     scale=args.scale, samples=args.samples, cpu_only=args.cpu)

    video = assemble(spec, plan, data, voice, out / "frames", style, out / "video.mp4",
                     seed=spec.music.seed, burn_captions=not args.no_captions)
    print(f"wrote {video}")
    return 0


def cmd_approve(args) -> int:
    from simchan.publish import approve

    path = approve(Path(args.run_dir) / "video.mp4", args.reviewer)
    print(f"approved: {path}")
    return 0


def cmd_upload(args) -> int:
    from simchan.publish import upload

    spec, _ = load_spec(args.spec)
    upload(_run_dir(args, spec) / "video.mp4", spec)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simchan")
    ap.add_argument("--runs", default="runs", help="Folder that holds one run folder per spec id.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="Check a spec against the schema and its sim.")
    p.add_argument("spec")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("schema", help="Print the JSON Schema for specs and sim params.")
    p.set_defaults(fn=cmd_schema)

    for name, fn, helptext in [
        ("simulate", cmd_simulate, "Run the sim and write sim.npz."),
        ("plan", cmd_plan, "Map video frames to sim frames and write plan.json."),
        ("encode", cmd_encode, "Encode rendered frames into video.mp4."),
        ("upload", cmd_upload, "Upload an approved video (not implemented yet)."),
    ]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("spec")
        p.set_defaults(fn=fn)

    p = sub.add_parser("render", help="Render scenes with Blender.")
    p.add_argument("spec")
    p.add_argument("--scene", action="append", help="Render only this scene id (repeatable).")
    p.add_argument("--scale", type=int, default=100, help="Resolution percentage, e.g. 50 for previews.")
    p.add_argument("--samples", type=int, help="Override render samples.")
    p.add_argument("--max-frames", type=int, help="Render only the first N frames of each scene.")
    p.add_argument("--cpu", action="store_true", help="Do not try to use a GPU.")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("make", help="Simulate, voice, plan, render and assemble one style into a video.")
    p.add_argument("spec")
    p.add_argument("--style", choices=["diorama", "neon", "documentary"])
    p.add_argument("--scale", type=int, default=100, help="Resolution percentage, e.g. 50 for previews.")
    p.add_argument("--samples", type=int, help="Override render samples.")
    p.add_argument("--cpu", action="store_true", help="Do not try to use a GPU.")
    p.add_argument("--no-captions", action="store_true", help="Do not burn captions into the picture.")
    p.set_defaults(fn=cmd_make)

    p = sub.add_parser("approve", help="Record that a person reviewed video.mp4 (required before upload).")
    p.add_argument("run_dir")
    p.add_argument("--reviewer", required=True)
    p.set_defaults(fn=cmd_approve)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
