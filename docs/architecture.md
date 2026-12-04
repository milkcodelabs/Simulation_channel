# Architecture

## Principles

1. **Accuracy first.** Every sim ships with tests against closed-form or
   published results, run with fixed seeds and tolerances in standard errors.
   A video can only show a sim whose tests pass.
2. **Cheap per video.** The AI writes one YAML spec (a few hundred tokens of
   output). No AI runs inside the pipeline.
3. **Files between steps.** Each step reads and writes files in
   `runs/<spec id>/`, so any step can be rerun alone, cached, or moved to
   another machine (for example rendering on a rented GPU).
4. **Renderers never import sims.** Sims write plain per-frame arrays
   (`framedata.py`); Blender scripts read them with NumPy only.

## Steps

| Step | Input | Output | Status |
|---|---|---|---|
| validate | `spec.yaml` | errors, one per line | done |
| simulate | spec | `sim.npz` | done |
| voice | spec beats | `beats/<id>.wav` + word timings | interface only |
| plan | spec, `sim.npz`, beat durations | `plan.json` | done (durations estimated from word count until TTS exists) |
| render | `plan.json`, `sim.npz` | `frames/<scene>/frame_####.png` | proof of concept |
| assemble | frames, audio, overlays, music | `video.mp4` | frame encoding only |
| review | `video.mp4` | `approved.json` (holds the file's SHA-256) | done |
| upload | approved video, spec metadata | YouTube video id | interface only; refuses without approval |

## Timing

A beat lasts as long as its narration audio plus `pad_after`. Scenes inside a
beat split that time by `weight`, and each scene's day range is time-stretched
to fit. So the spec never mentions frames or seconds, and changing the voice
or the speaking rate re-times the video automatically.

## Render

One Blender process per scene (`blender -b --python <script> -- --plan ...
--scene ...`). Scenes are independent, so they can render in parallel or on
several machines. Cycles picks OptiX/CUDA when available and falls back to
CPU. The proof of concept renders at about 1-3 s per 960x540 frame on 4 CPU
cores at 16 samples; an RTX 5060 Ti should be well over 10x faster.

## Next milestones

1. TTS (Kokoro) with word timings, feeding real beat durations into `plan`.
2. Overlays (title cards, counters, charts) rendered as transparent PNG
   sequences with matplotlib and composited by FFmpeg, plus music ducking and
   captions.
3. Time-lapse rendering for long day ranges (see decisions).
4. YouTube upload via the Data API with OAuth, private by default.
5. A second sim to prove the registry is general.
