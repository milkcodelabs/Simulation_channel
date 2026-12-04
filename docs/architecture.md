# Architecture

The channel covers many kinds of simulation: evolution in an arena, an
epidemic spreading through a city, a spacecraft passing through a debris
field, a capsule breaking up on reentry. The framework is therefore
domain-general. Each kind of simulation is a **domain plugin**, and the
natural-selection sim is just the first one.

## Principles

1. **Accuracy first.** Every domain ships validation tests that compare it
   against closed-form results, published reference cases or established
   codes, with fixed seeds and tolerances given in standard errors. A video can
   only use a sim whose tests pass. Where the theory is only approximate, the
   tests and `decisions.md` say so.
2. **Realistic by default.** That means real boundaries (no wrap-around
   worlds), real units (SI internally), real-world anchors for time and scale,
   and parameters taken from literature with citations in the params model.
3. **Cheap per video.** The AI writes one YAML spec. No AI runs inside the
   pipeline: simulation, rendering, voice, music, assembly and upload are all
   deterministic code.
4. **Files between steps.** Each step reads and writes files in
   `runs/<spec id>/`. Any step can be rerun on its own, cached, or moved to
   another machine (for example rendering on a rented GPU).
5. **Renderers never import sims.** Sims write plain arrays. Blender scripts
   read them with NumPy only.

## Pipeline

```
spec.yaml ─► simulate ─► plan ─► render (Blender) ─┐
              sim.npz    plan.json  frames/<scene>/ │
                 │                                  ├─► assemble (FFmpeg) ─► review ─► upload
                 ├─► music (procedural) ─ music.wav ┤      video.mp4        approved.json
spec beats ──────┴─► voice (TTS) ── beats/*.wav ────┘
```

| Step | Status |
|---|---|
| validate, simulate, plan | done |
| render | proof of concept (natural selection, per-object keyframes, day/night lighting) |
| voice | interface only |
| music | planned (below) |
| assemble | frame encoding only; overlays, audio mix and captions to do |
| review gate | done |
| upload | interface only; refuses an unapproved video |

## Domain plugin interface

A domain is a package under `simchan/sims/<domain>/` registered in
`sims/__init__.py`. It provides:

| Piece | What it is |
|---|---|
| `Params` | pydantic model with units and literature sources in field descriptions. The spec's `sim.params` is validated against it. |
| `run(params, seed) -> FrameData` | headless, deterministic simulation |
| `analytic.py` + `tests/` | predictions and validation tests |
| `series` | per-step statistics usable in chart overlays (e.g. `infected`, `altitude_km`) |
| `events` | discrete events for overlays, sound and camera cues (infection, collision, breakup, birth) |
| `world` | static assets the scene needs (city footprint, Earth parameters, spacecraft parts) |
| `clock` | how sim time maps to real time (`seconds_per_unit`, an epoch, day length if any), used by time indicators |
| scene kit | a Blender script under `render/blender_scripts/` that turns `FrameData` into a scene |

### FrameData v2 (needed before the second domain)

The current format already has entity groups, stable ids, ragged per-frame
tables and series. The next domains need four additions, all optional so the
natural-selection sim keeps working:

- **3D state:** `z` and an orientation quaternion `qw, qx, qy, qz` per entity.
- **Coordinate frame and units** in `meta`: for example `local_m` (arena),
  `enu_m` (city, metres east/north/up of an origin with lat/lon), `eci_km`
  (orbits), `geodetic` (reentry).
- **`events` table:** `time, kind, entity ids, x, y, z, payload`.
- **Variable time step:** `frame_time` in real seconds, and the timeline
  samples by time, not by frame index. Reentry needs fine steps near peak
  heating and coarse ones elsewhere.

Large worlds (a city with 50k agents) store positions as float32 and can split
the `.npz` into chunks per time window.

## Engines per domain

| Domain | Sim engine | Validation | Scene |
|---|---|---|---|
| **Natural selection** (done) | NumPy + SciPy KD-tree, own code | swept-area Poisson rates, mean-field depletion, ESS | walled arena, blob creatures |
| **Epidemic in a city** | Own agent-based engine (NumPy + Numba) for full control of geometry, or [Starsim](https://docs.idmod.org/projects/starsim/en/latest) (IDM's successor to Covasim) for the disease layer. City from OpenStreetMap through OSMnx (roads, buildings, land use). Synthetic population: households, schools and workplaces, with daily schedules. Transmission per location type: close contact, an indoor aerosol model (Wells-Riley with ventilation), surfaces. Interventions: masks, ventilation, distancing, vaccination, testing and isolation. | Well-mixed limit must reproduce SEIR ODEs and the final-size relation `z = 1 - exp(-R0 z)`; measured R0 and generation interval match the inputs; Wells-Riley indoor risk matches its formula; compare to published Covasim scenarios | City extruded from OSM building footprints; agents as instanced points or people; infection state as colour; buildings glow by indoor infection risk |
| **Spacecraft in a debris field** | Two-body + J2 + drag propagator (own RK45/DOP853 in SciPy), SGP4 for catalogue objects from CelesTrak TLEs, [hapsira](https://hapsira.readthedocs.io/) (maintained fork of poliastro) for orbit utilities. Synthetic debris clouds from the NASA Standard Breakup Model. Conjunctions: closest approach and collision probability (Foster/Chan 2D Pc). | Energy and angular momentum conservation; J2 nodal precession vs analytic; SGP4 against Vallado's test vectors; breakup-model distributions vs the published curves | Earth (NASA Blue Marble, public domain), instanced debris with motion streaks, a modelled station; insets for the km-vs-metre scale gap |
| **Reentry and breakup** | 3-DOF trajectory (6-DOF for tumbling parts) with US Standard Atmosphere 1976 or NRLMSISE-00 (`pymsis`), Mach-dependent drag, Sutton-Graves stagnation heating, object-oriented demise (parent breaks up around 78 km, then each part heats and ablates by heat balance against its material's melting point), in the style of NASA DAS / ESA DRAMA; the open-source [FOSTRAD](https://strathprints.strath.ac.uk/63542/) is a reference to check against | Allen-Eggers ballistic entry solution (velocity vs altitude, altitude of peak deceleration); published demise altitudes for reference objects (aluminium spheres, tanks) | Craft modelled as named parts, pre-fractured for the breakup; plasma-sheath and ablation-trail shaders driven by heat flux; Earth curvature and atmosphere |

Physics always comes from the sim. Blender's own physics (rigid bodies, cloth,
smoke) is only used for decoration that has no physical meaning, such as
sparks, and the video never presents it as a result.

## 3D scenes at scale

The proof of concept creates one Blender object per creature and keyframes it,
which is fine for about 200 entities. Cities and debris fields need 10^4 to
10^5 entities, so the general renderer switches to:

1. `plan` exports each scene's slice of `FrameData` as a **USD point cache**
   (positions, orientations and attributes as time samples, written with
   `usd-core`).
2. A shared Blender library loads it and draws entities with **Geometry Nodes
   instancing**: one mesh per entity kind, and colour/scale from attributes.
   This fits 100k instances in 16 GB of VRAM.
3. Each domain's scene kit only builds the environment (arena, city, Earth,
   craft) and picks a look preset. Cameras, lighting rigs, overlays and time
   indicators are shared.

Camera language becomes a small vocabulary in the spec: `establishing`,
`orbit`, `follow <id>`, `closeup <region>`, `track <event>`, `split` (two runs
side by side for comparisons), with easing and cuts handled by the renderer.

## Time indicators

Every video has to make clear how fast time is passing, using something
familiar.

- **Day/night lighting** (implemented): the sun rises at the start of each
  sim day and sets at the end, so a day of foraging is one sunrise to one
  sunset. It is used when a scene gives at least about 45 video frames to each
  day. Below that the cycle would strobe, so the light holds still and the
  overlay clock takes over.
- **Overlay clock and rate label:** a day counter or calendar plus a rate,
  such as "1 second = 10 days" or "real time", drawn by the overlay step.
- **Domain anchors:** a city epidemic shows the date, weekday and clock time,
  with rush hours and nights visible in agent movement; orbital scenes show
  Earth turning under the orbit and an orbit counter ("90 minutes per lap");
  reentry shows altitude, speed in Mach and km/s, and temperature, plus a
  "slowed down 10x" label.
- **Comparisons generated from data:** rules such as "faster than a rifle
  bullet" or "hotter than lava" are triggered by thresholds in the series, so
  the narration can use them without the AI computing anything.

## Procedural music

Music is generated for every video and is part of the channel's identity.

- **Channel sound palette:** a fixed set of instruments and effects, a home
  key and mode, and a short motif that works as a sonic logo. It is stored in
  `assets/music/palette.yaml`, so every video sounds related.
- **Per-video arrangement:** the spec gives a mood per beat (calm, curious,
  tense, triumphant, ominous). A rule-based composer (Python, writing MIDI)
  arranges the palette over the beat timeline, so sections change exactly
  where the narration changes.
- **Driven by the data:** sim series and events modulate the music. For
  example, the epidemic curve drives harmonic tension and density, debris
  passes trigger percussion, and breakup events hit accents. The music then
  follows what is on screen without anyone scoring it by hand.
- **Synthesis:** MIDI is rendered offline with open-source instruments, such
  as FluidSynth with permissively licensed SoundFonts, or the Surge XT synth
  through its Python bindings. Effects come from Pedalboard. Every licence is
  checked and recorded in `assets/music/LICENSES.md`. The tools' own licences
  (GPL/LGPL) do not restrict the audio we render with them.
- **Mixing:** the music ducks under the voice (FFmpeg sidechain compression),
  and the final mix is normalised to YouTube's loudness target (about
  -14 LUFS).
- **Generative audio models**, such as Stable Audio 3 (open weights since May
  2026), are an optional later layer for texture stems. They need a licence
  check before use on a monetised channel. Meta's MusicGen weights are
  non-commercial (CC-BY-NC), so they are out.

The composer is deterministic: the same spec and seed always give the same
track, which keeps re-renders consistent and the cost per video at zero.

## The spec, generalised

The spec keeps its shape; three things are added:

```yaml
sim: {name: epidemic.city, seed: 7, params: {...}}       # params validated by the domain
beats:
  - id: outbreak
    narration: ...
    mood: tense                                          # drives the music
    scenes:
      - id: s1
        time: ["2027-03-02T07:00", "2027-03-09T07:00"]   # sim time, in the domain's clock
        camera: {shot: establishing}
        time_indicator: {kind: clock, rate_label: true}
music: {palette: channel-default, intensity_from: infected}
```

## Compute

- **Sims:** NumPy and Numba on CPU. A 50k-agent city for 90 days should take
  minutes, and reentry and orbits seconds.
- **Render:** Cycles with OptiX on the RTX 5060 Ti; rented GPUs through the
  render Docker image when a video is too heavy. Scenes render as independent
  processes, so they can be spread across machines.
- **Voice and music:** CPU, a few minutes per video.

## Milestones

1. **Done:** natural-selection domain, spec format, plan, first renders, review gate.
2. **Core generalisation:** FrameData v2, USD point caches with Geometry Nodes
   instancing, overlay renderer (titles, clocks, charts), Kokoro TTS with
   word timings, music v1 (palette, rule-based composer, synth render), full
   assembly with captions. Ends with one complete natural-selection video.
3. **Epidemic in a city:** reuses the agent machinery and adds city
   geometry. Biggest audience appeal.
4. **Reentry and breakup:** few entities but heavy visual effects.
5. **Debris field:** needs the scale tricks (metres to thousands of km) and
   orbital validation.
6. **YouTube upload** and scheduling, after the first videos are reviewed by hand.
