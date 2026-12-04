"""Validation of the speed-selection sim against swept-area and mean-field predictions.

Each statistical test uses fixed seeds and a tolerance of a few standard
errors (or a stated relative bound where the theory itself is approximate),
so the tests are deterministic and fail only if the physics changes.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from simchan.sims.natural_selection import SpeedSelectionParams, SpeedSelectionSim
from simchan.sims.natural_selection import analytic as A


def _one_day(p: SpeedSelectionParams, speeds: np.ndarray, seed: int) -> np.ndarray:
    sim = SpeedSelectionSim(p.model_copy(update={"initial_population": len(speeds)}), seed)
    sim.pop.speed[:] = speeds
    return sim.step_day().food_eaten


@pytest.mark.parametrize("speed", [2.0, 5.0, 9.0])
def test_sparse_intake_is_poisson_with_swept_area_mean(speed):
    """Few creatures, lots of food: meals are Poisson with mean rho (pi R^2 + 2 R v tau)."""
    p = SpeedSelectionParams(arena_size=400.0, food_per_day=3200)  # rho = 0.02
    n = np.concatenate([_one_day(p, np.full(20, speed), s) for s in range(60)])  # 1200 creature-days
    # 20 creatures deplete under 1% of the food, so correct the density with the mean-field model.
    lam = float(A.mean_field_intake(p, np.full(20, speed))[0])
    assert abs(lam / float(A.sparse_intake(p, speed, 0.02)) - 1) < 0.01
    assert abs(n.mean() - lam) < 3.5 * np.sqrt(lam / n.size), (n.mean(), lam)
    assert abs(n.var(ddof=1) / n.mean() - 1) < 0.15
    k = np.arange(5)
    expected = np.append(stats.poisson.pmf(k, lam), stats.poisson.sf(4, lam)) * n.size
    observed = np.append([(n == i).sum() for i in k], (n >= 5).sum())
    keep = expected >= 5
    chi2 = (((observed - expected) ** 2) / expected)[keep].sum()
    assert stats.chi2.sf(chi2, keep.sum() - 1) > 1e-3


@pytest.mark.parametrize("n,speed", [(20, 5.0), (80, 2.0), (80, 5.0), (150, 8.0)])
def test_competition_matches_mean_field_depletion(n, speed):
    """With scarce food, mean meals per creature follow the mean-field depletion model within 3%."""
    p = SpeedSelectionParams()
    eaten = np.concatenate([_one_day(p, np.full(n, speed), s) for s in range(12)])
    lam = float(A.mean_field_intake(p, np.full(n, speed))[0])
    se = eaten.std() / np.sqrt(eaten.size)
    assert abs(eaten.mean() - lam) < max(3 * se, 0.03 * lam), (eaten.mean(), lam, se)


@pytest.mark.parametrize("speed", [4.0, 8.0, 12.0])
def test_coverage_curve_gives_exact_single_creature_intake(speed):
    """In the walled arena, plentiful food: meals match rho0 * U(v tau) from the measured coverage curve within 1%.

    This is the geometry correction (wall bounces, self-overlap) that the
    plain strip formula 2 R v tau misses by about 5%.
    """
    p = SpeedSelectionParams(food_per_day=1800, initial_population=10)
    eaten = np.concatenate([_one_day(p, np.full(10, speed), s) for s in range(60)])
    lam = float(A.bounded_intake(p, np.full(10, speed))[0])
    assert abs(eaten.mean() / lam - 1) < max(0.01, 3.5 * np.sqrt(lam / eaten.size) / lam), (eaten.mean(), lam)
    strip = float(A.mean_field_intake(p, np.full(10, speed))[0])
    assert strip > lam  # the naive strip formula overestimates


def test_mixed_speeds_split_food_as_bounded_theory_predicts():
    """Slow and fast creatures sharing scarce food: each group's intake within 3% of the bounded-arena theory."""
    p = SpeedSelectionParams()
    speeds = np.where(np.arange(80) % 2 == 0, 2.0, 8.0)
    totals = np.zeros(2)
    days = 40
    for s in range(days):
        e = _one_day(p, speeds, s)
        totals += [e[speeds == 2.0].mean(), e[speeds == 8.0].mean()]
    observed = totals / days
    th = A.bounded_intake(p, speeds)
    predicted = np.array([th[0], th[1]])
    assert np.all(np.abs(observed / predicted - 1) < 0.03), (observed, predicted)


def test_energy_limits_forage_time_and_walls_hold():
    """tau = E0/(b + c v^2); creatures never leave the arena; path length is exactly v * tau."""
    p = SpeedSelectionParams(wander=0.0, initial_speed=6.0, initial_population=30, food_per_day=1)
    sim = SpeedSelectionSim(p, 0)
    res = sim.step_day()
    tau = p.energy_budget / (p.base_cost + p.speed_cost * 36)
    assert np.allclose(res.forage_time, tau)
    assert np.all((sim.pop.pos >= 0) & (sim.pop.pos <= p.arena_size))
    # Path length: integrate recorded motion at full resolution.
    from simchan.framedata import FrameRecorder

    sim = SpeedSelectionSim(p.model_copy(update={"record_every": 1}), 1)
    rec = FrameRecorder()
    start = sim.pop.pos.copy()
    sim.step_day(rec)
    data = rec.finish(meta={})
    xs = np.stack([data.frame("agent", i)["x"] for i in range(data.n_frames)])
    ys = np.stack([data.frame("agent", i)["y"] for i in range(data.n_frames)])
    xs = np.vstack([start[:, 0], xs])
    ys = np.vstack([start[:, 1], ys])
    # Each step is straight except at a bounce, where the polyline is shorter by under one step.
    length = np.hypot(np.diff(xs, axis=0), np.diff(ys, axis=0)).sum(axis=0)
    assert np.all(length <= 6.0 * tau + 1e-6)
    assert np.all(length > 6.0 * tau - 6.0 * p.dt * 4)


def test_fate_rule_matches_expected_offspring():
    """Mean survivors plus offspring per creature equals the mean of W over the meal distribution."""
    p = SpeedSelectionParams()
    eaten = np.concatenate([_one_day(p, np.full(60, 5.0), s) for s in range(15)])
    contribution = (eaten >= 1).astype(int) + (eaten >= 2)
    lam = eaten.mean()
    # If meals are Poisson(lam), W(lam) predicts the mean contribution.
    assert abs(contribution.mean() - float(A.expected_offspring_from_food(lam))) < 3 * contribution.std() / np.sqrt(
        contribution.size
    )


def test_population_settles_near_mean_field_equilibrium():
    p = SpeedSelectionParams(days=60, initial_speed=5.0, mutation_sigma=0.0)
    sim = SpeedSelectionSim(p, seed=3)
    sim.run(record=False)
    observed = np.mean(sim.summary.population[-30:])
    predicted = A.equilibrium_population(p, 5.0)
    assert abs(observed / predicted - 1) < 0.12, (observed, predicted)


def test_ess_is_faster_than_efficient_speed_and_has_zero_gradient():
    p = SpeedSelectionParams()
    ess = A.ess_speed(p)
    assert A.efficient_speed(p) == pytest.approx(5.0)
    assert ess > 1.5 * A.efficient_speed(p)
    # Without competition (abundant food, tiny population) the ESS falls back to the efficient speed.
    sparse = p.model_copy(update={"arena_size": 2000.0, "food_per_day": 100_000, "carrying_capacity": 1})
    assert A.ess_speed(sparse) == pytest.approx(A.efficient_speed(sparse), rel=0.02)


@pytest.mark.slow
@pytest.mark.parametrize("start", [2.0, 20.0])
def test_evolved_speeds_match_distribution_theory(start):
    """The evolved population matches the mean-field evolution of the whole speed distribution.

    A single "best speed" does not exist here: once sprinters dominate, slower
    creatures that keep foraging after the sprinters run out of energy can
    invade, so a broad spread of speeds persists. evolve_distribution() follows
    that spread deterministically (infinite population). The sim, with about
    55 creatures and random drift, should match its mean within 8% and its
    spread within 30%.
    """
    p = SpeedSelectionParams(days=400, initial_speed=start, mutation_sigma=0.1)
    sim = SpeedSelectionSim(p, seed=7)
    speeds = []
    for d in range(p.days):
        res = sim.step_day()
        if d >= 150:
            speeds.append(sim.pop.speed.copy())
        sim.end_of_day(res)
    allsp = np.concatenate(speeds)
    theory = A.evolve_distribution(p, generations=600, start=start)
    g, x = theory["grid"], theory["dist"]
    mean = float((g * x).sum())
    sd = float(np.sqrt((x * (g - mean) ** 2).sum()))
    assert allsp.mean() > 1.6 * A.efficient_speed(p)
    assert abs(allsp.mean() / mean - 1) < 0.08, (allsp.mean(), mean)
    assert abs(allsp.std() / sd - 1) < 0.30, (allsp.std(), sd)


def test_bounded_ess_sits_between_efficient_speed_and_strip_theory():
    p = SpeedSelectionParams()
    ess = A.bounded_ess_speed(p)
    assert A.efficient_speed(p) * 1.8 < ess < A.ess_speed(p)


def test_no_selection_without_variation():
    p = SpeedSelectionParams(days=10, mutation_sigma=0.0)
    sim = SpeedSelectionSim(p, seed=5)
    sim.run(record=False)
    assert np.allclose(sim.summary.mean_speed, p.initial_speed)
    assert np.allclose(sim.summary.std_speed, 0.0)


def test_same_seed_same_output():
    p = SpeedSelectionParams(days=3)
    a = SpeedSelectionSim(p, seed=9).run()
    b = SpeedSelectionSim(p, seed=9).run()
    c = SpeedSelectionSim(p, seed=10).run()
    assert np.array_equal(a.groups["agent"]["x"], b.groups["agent"]["x"])
    assert np.array_equal(a.series["day_mean_speed"], b.series["day_mean_speed"])
    assert not np.array_equal(a.groups["agent"]["x"][:100], c.groups["agent"]["x"][:100])


def test_patchy_food_stays_inside_walls():
    p = SpeedSelectionParams(days=2, food_layout="patches", patch_spread=20.0)
    data = SpeedSelectionSim(p, seed=1).run()
    f = data.groups["food"]
    assert np.all((f["x"] >= 0) & (f["x"] <= p.arena_size) & (f["y"] >= 0) & (f["y"] <= p.arena_size))


def test_population_respects_carrying_capacity():
    p = SpeedSelectionParams(days=25, carrying_capacity=30, food_per_day=400, initial_population=20)
    sim = SpeedSelectionSim(p, seed=2)
    sim.run(record=False)
    assert max(sim.summary.population) <= 30
