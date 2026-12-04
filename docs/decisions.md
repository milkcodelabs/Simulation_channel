# Decisions

## Made in the first PR

- **Sim model: speed vs energy.** Creatures with a heritable speed forage on
  a 2D periodic arena. Moving fast finds more food but costs energy as `v^2`.
  0 meals = die, 1 = survive, 2 = survive and one offspring with a mutated
  speed. Theory predicts the population evolves to `v* = sqrt(b/c)`, and the
  sim does (tests start below and above the optimum).
- **What is validated** (`tests/test_natural_selection.py`):
  - food eaten per day is Poisson with mean `rho * 2 R v tau(v)` (kinetic
    swept-area formula), for straight and curving paths, at 3 speeds;
  - the first day adds the start disk `rho * pi R^2`;
  - energy runs out at exactly `tau = E0 / (b + c v^2)`;
  - expected survivors plus offspring match `W = 2 - 2e^-l - l e^-l`;
  - two-type competition follows the replicator equation;
  - mean speed converges to `sqrt(b/c)` from either side;
  - determinism, no drift without variation, carrying capacity.
  Shrinking the eating radius by 5% makes the encounter tests fail, so the
  tests are sensitive enough to catch real errors.
- **Food respawns when eaten** and the carrying-capacity cull is random. This
  keeps the math exact, but it means creatures barely compete for food.
- **Paths curve smoothly** (curvature never tighter than radius 2R). Jittery
  random turning made slow creatures re-sweep their own trail and broke the
  swept-area formula by up to 10%.
- **Frame data is `.npz`** so Blender's bundled Python can read it with no
  extra packages.
- **Cycles by default.** It renders identically headless on CPU, a local RTX
  card, or a rented GPU. EEVEE is faster but needs a GPU display context
  headless; it is an option in the spec.
- **Speed colours:** blue (slow) to orange (fast) through violet and pink,
  avoiding green, which is the food colour.

## Open, for Michael

1. **Arena edges.** The arena wraps around (torus), so a creature leaving one
   edge appears on the opposite one. That is what keeps the maths simple, but
   it can look odd in 3D. Options: keep wrapping, or switch to walls (needs a
   small correction to the theory and re-validated tests).
2. **Competition for food.** Right now food respawns instantly, so creatures
   barely compete. Primer-style videos usually have a fixed food supply per
   day, which makes the story richer (crowding, boom and bust) but the theory
   is no longer closed-form; validation would compare against a numerical
   mean-field model instead.
3. **Long time ranges.** A scene covering 80 days in 10 seconds can't show
   creatures moving smoothly. Options: show only one day per few generations
   with a counter, a top-down "trail" time-lapse, or let charts carry those
   beats.
4. **Voice.** Kokoro (fast, many stock voices) vs F5-TTS (voice cloning).
   Cloning needs a reference recording you have the rights to.
5. **Music.** Source and licence (YouTube Audio Library, or a paid library).
6. **Channel name, style and branding**, which feed the look presets.
