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
- **Open: the mean-field gap.** The mean-field evolutionarily stable speed is
  12.1, but the sim settles at about 10. Direct measurement shows mean-field
  overstates the edge a slightly faster creature gets in a crowd, by about 4%.
  The gap is not caused by the walls (it persists in a 3x larger arena) or by
  the finite population (the correction is under 1%). Until it is explained,
  narration should say "about twice the efficient speed", which the sim
  supports, not quote 12. A better theory (pair correlations between
  creatures' paths) or a sim-based invasion analysis would close it.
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

## Open, for Michael

1. **Real or fictional places and craft.** A real city (OpenStreetMap data,
   ODbL attribution required) and real spacecraft such as the ISS are more
   engaging. But an epidemic "in Paris" or the ISS "hit by debris" can read as
   a prediction, so these would need clear "hypothetical scenario" framing.
   The alternative is realistic but fictional cities and craft.
2. **Music approach.** Recommended: rule-based composition with open-source
   synths, which is deterministic, costs nothing and carries no licence risk.
   The alternative, or an added layer, is AI-generated stems, once a model's
   licence clearly allows monetised use.
3. **Order of the next domains.** Recommended: core generalisation first, then
   the city epidemic, then reentry, then the debris field.
4. **Voice.** Kokoro (fast, stock voices) or F5-TTS (cloned voice, which
   needs a reference recording you have rights to).
5. **The mean-field gap.** Whether to spend time closing it now or ship the
   natural-selection video with the "about twice" framing.
6. **Channel name and visual identity**, which feed the look presets and the
   music palette.
