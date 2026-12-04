# Decisions

## Settled with Michael (2026-12-04)

- **3D visuals in Blender**, rendered on Michael's RTX 5060 Ti, with rented
  GPUs as a fallback.
- **The scope is broad:** city epidemics, debris fields, reentry breakups and
  more. The framework is domain-general (see `architecture.md`).
- **Simulations must look and behave realistically.** No wrap-around worlds:
  the arena has solid walls.
- **Food and scenarios must be interesting to watch.** Food is now scarce and
  shared, so creatures compete.
- **Long time-lapses must show time passing** with a day/night cycle or
  another familiar indicator.
- **Music is generated for every video** and is part of the channel's identity.

## Natural-selection domain

- **Model:** creatures with a heritable speed forage in a walled arena.
  `food_per_day` items appear at dawn and leftovers rot at dusk. Energy costs
  `b + c v^2` per unit time. 0 meals = die, 1 = survive, 2 = survive and one
  offspring with a mutated speed. An optional `food_layout: patches` clusters
  food for more interesting scenes.
- **The story it tells:** alone, the best speed would be the energy-efficient
  `sqrt(b/c) = 5`. With shared food, a meal eaten early is a meal rivals
  can't get, and the population races up to about 10.
- **Validated** (`tests/test_natural_selection.py`):
  - with plenty of food, meals are Poisson with mean `rho (pi R^2 + 2 R v tau)`, at 3 speeds;
  - with scarce food, intake matches a mean-field depletion model within 3%
    (single speed) and 6% (mixed speeds);
  - energy runs out at exactly `tau = E0/(b + c v^2)`, creatures stay inside
    the walls, and path length is `v tau`;
  - the fate rule, the equilibrium population size (within 12%), and
    determinism;
  - evolution from 2 and from 20 settles far above the efficient speed.
- **The 10 vs 12 gap, resolved.** Mean-field theory predicted an
  evolutionarily stable speed of 12.1; the sim settles near 10. Two causes:
  1. *Geometry.* A walled arena forces paths to bend and re-cross; the strip
     formula `2 R v tau` overstates swept area. `coverage_curve` measures the
     area a path covers as a function of its length (rasterised from the sim's
     own motion rules), and `bounded_*` theory built on it predicts single
     creature intake within 0.3% and moves the ESS to 11.45.
  2. *No single winner.* Fast creatures eat early but burn out; slow ones are
     still awake when the sprinters stop, and get the leftovers. That
     frequency dependence keeps the population a spread of speeds, so no one
     ESS describes it. `evolve_distribution` iterates the full replicator-
     mutator over a speed grid and predicts mean 10.1, sd 3.0; the sim gives
     about 9.6 to 10, sd 2.8. A slow test checks this from two starting speeds.
  Narration now says "settles near ten, twice the efficient speed, yet never
  becomes one speed".
- **Paths curve smoothly** (turning radius at least 2R). Jittery random
  turning made slow creatures re-sweep their own trail and broke the
  swept-area formula by up to 10%.

## Rendering

- **Cycles by default:** it renders the same way on CPU, a local RTX card or
  a rented GPU.
- **Day/night lighting** is used when a scene gives each sim day at least 45
  video frames. Below that the light holds still and the overlay clock shows
  time passing.
- **Speed colours:** blue (slow) to orange (fast) through violet and pink,
  avoiding green, which is the food colour.
- **One object per entity is a proof-of-concept shortcut.** Big scenes move to
  USD point caches with Geometry Nodes instancing (`architecture.md`).

## Michael's choices (2026-12-04)

- **Real craft:** the ISS (debris field) and Mir (reentry and breakup, as it
  happened in 2001). Framing still marks hypothetical scenarios as such.
- **Music:** rule-based NumPy synths, one track per video. Three palettes
  (diorama, neon, documentary), moods per narration beat, a sim data curve
  driving the arpeggio, and a shared four-note channel motif.
- **Style first:** before new domains, the arena video is rendered end to end
  in three looks (diorama, neon, documentary) with matching music, so a
  channel style can be chosen. Then: city epidemic, Mir reentry, ISS debris.
- **Long runs** (full renders, long tests) run in the cloud right away.
- **Voice:** Kokoro `am_michael` for the test videos.

## Still open, for Michael

1. Which of the three styles (or which mix) becomes the channel look.
2. Channel name.
3. Voice: keep Kokoro or clone a voice with F5-TTS (needs a recording you have
   rights to).
