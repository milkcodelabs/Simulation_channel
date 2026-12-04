# Simulation channel

Pipeline for an automated YouTube channel of accurate science simulations,
rendered in 3D with Blender.

Per video, the only creative input is a small YAML **video spec**: which sim,
its parameters and seed, the narration split into beats, and the scenes that
show each beat. Everything after that is deterministic code with no AI in the
loop:

```
spec.yaml ──► simulate ──► plan ──► render (Blender) ──► voice (TTS) ──► assemble (FFmpeg) ──► review ──► upload
              sim.npz      plan.json  frames/<scene>/     beats/*.wav      video.mp4          approved.json
```

The framework is domain-general: each kind of simulation (natural selection,
city epidemics, debris fields, reentry breakups, ...) is a plugin with its own
validation tests and Blender scene kit. Music is generated per video.

Status: simulate, plan, render (with day/night lighting) and a basic encode
work for the natural-selection domain. Voice, music, overlays, captions and
upload are next. See [docs/architecture.md](docs/architecture.md) and
[docs/decisions.md](docs/decisions.md).

## Quick start

```bash
pip install -e ".[dev]"
pytest -m "not slow"             # fast tests (~45 s)
pytest                           # includes the long evolution runs (~1 min more)

simchan validate specs/examples/speed-vs-energy.yaml
simchan simulate specs/examples/speed-vs-energy.yaml   # -> runs/speed-vs-energy/sim.npz
simchan plan     specs/examples/speed-vs-energy.yaml   # -> plan.json (durations estimated until TTS exists)
simchan render   specs/examples/speed-vs-energy.yaml --scene hook-wide --scale 50 --samples 16
simchan encode   specs/examples/speed-vs-energy.yaml   # -> video.mp4
```

Rendering needs Blender 4.2+ on `PATH` (or `SIMCHAN_BLENDER=/path/to/blender`).
Alternatively install the `bpy` wheel into a Python version it supports and set
`SIMCHAN_BPY_PYTHON` to that interpreter. Cycles uses OptiX on RTX cards
automatically and falls back to CPU.

`simchan schema` prints the JSON Schema for specs and every sim's parameters.
That output is the reference the AI writes specs against.

## Layout

```
src/simchan/
  spec/            video spec schema (pydantic) + loader that cross-checks the sim
  sims/            sim registry; one package per sim
    natural_selection/  model.py (the sim), analytic.py (closed-form predictions)
  framedata.py     per-frame output format shared by all sims and renderers (.npz)
  timeline.py      spec + sim output -> render plan (video frame -> sim frame)
  render/          Blender runner; blender_scripts/ run inside Blender, no simchan imports
  voice/           TTS (stub, interface defined)
  assemble/        FFmpeg (frame encoding works; audio/overlays/captions to do)
  publish/         human review gate (works) + YouTube upload (stub)
  cli.py           `simchan` command
specs/examples/    example video specs
tests/             validation tests against analytical results
docker/            portable render image for rented GPUs
```

## Adding a sim

1. Add `sims/<name>/` with a pydantic params model and `run(params, seed) -> FrameData`.
2. Write validation tests against known analytical or published results.
3. Add a Blender scene script under `render/blender_scripts/`.
4. Register it in `sims/__init__.py`.
