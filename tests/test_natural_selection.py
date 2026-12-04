"""Validation of the speed-selection sim against closed-form results.

Each statistical test uses a fixed seed and a tolerance of several standard
errors, so it is deterministic and fails only if the physics is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize, stats

from simchan.sims.natural_selection import SpeedSelectionParams, SpeedSelectionSim
from simchan.sims.natural_selection import analytic as A


def _sparse_params(**kw) -> SpeedSelectionParams:
    """A big arena with few creatures, so creatures do not compete for food."""
    base = dict(
        arena_size=400.0,
        food_count=3200,  # rho = 0.02
        initial_population=60,
        carrying_capacity=10_000,
        mutation_sigma=0.0,
        days=1,
    )
    base.update(kw)
    return SpeedSelectionParams(**base)


def _food_counts(p: SpeedSelectionParams, speed: float, days: int, seed: int) -> np.ndarray:
    """Food eaten per creature on days 1..days (after the first day), at one fixed speed, no births or deaths."""
    sim = SpeedSelectionSim(p.model_copy(update={"initial_speed": speed}), seed)
    sim.step_day()  # day 0 includes the start disk; see test_first_day_includes_start_disk
    return np.concatenate([sim.step_day().food_eaten for _ in range(days)])


@pytest.mark.parametrize("wander", [0.0, 0.05])
@pytest.mark.parametrize("speed", [1.0, 5.0, 9.0])
def test_food_encounters_are_poisson_with_kinetic_mean(speed, wander):
    """Mean food eaten matches rho * 2 R v tau(v) and the count is Poisson.

    wander=0 is straight-line motion; wander=0.05 is the default curving path.
    """
    p = _sparse_params(wander=wander, initial_population=300)
    n = _food_counts(p, speed, days=10, seed=11)  # 3000 creature-days: SE is 1-2% of the mean
    lam = float(A.expected_food(p, speed))
    se = np.sqrt(lam / n.size)
    assert abs(n.mean() - lam) < 3.5 * se, (n.mean(), lam, se)
    # Poisson: variance equals mean (index of dispersion ~ 1).
    assert abs(n.var(ddof=1) / n.mean() - 1) < 0.2
    # Chi-square goodness of fit against Poisson(lam) on bins 0..4, 5+.
    k = np.arange(5)
    expected = np.append(stats.poisson.pmf(k, lam), stats.poisson.sf(4, lam)) * n.size
    observed = np.append([(n == i).sum() for i in k], (n >= 5).sum())
    keep = expected >= 5
    chi2 = (((observed - expected) ** 2) / expected)[keep].sum()
    assert stats.chi2.sf(chi2, keep.sum() - 1) > 1e-3


def test_first_day_includes_start_disk():
    """On day 0 a creature also eats the food in the disk it starts in: rho * (pi R^2 + 2 R v tau)."""
    p = _sparse_params(initial_population=1500, initial_speed=1.0, arena_size=800.0, food_count=12_800)
    n = SpeedSelectionSim(p, seed=4).step_day().food_eaten
    lam = float(A.expected_food(p, 1.0, first_day=True))
    assert abs(n.mean() - lam) < 3.5 * np.sqrt(lam / n.size), (n.mean(), lam)


def test_energy_limits_forage_time():
    """A creature stops exactly when its energy runs out: tau = E0 / (b + c v^2), capped at the day length."""
    p = _sparse_params()
    sim = SpeedSelectionSim(p.model_copy(update={"initial_speed": 6.0, "initial_population": 3}), 0)
    start = sim.pop.pos.copy()
    res = sim.step_day()
    tau = p.energy_budget / (p.base_cost + p.speed_cost * 36)
    assert np.allclose(res.forage_time, tau)
    # With no turning, displacement is exactly v * tau.
    sim2 = SpeedSelectionSim(
        p.model_copy(update={"initial_speed": 6.0, "initial_population": 3, "wander": 0.0}), 0
    )
    start = sim2.pop.pos.copy()
    sim2.step_day()
    disp = (sim2.pop.pos - start + p.arena_size / 2) % p.arena_size - p.arena_size / 2
    assert np.allclose(np.linalg.norm(disp, axis=1), 6.0 * tau)


def test_expected_offspring_matches_fate_rule():
    """Mean (survivors + offspring) per creature matches W(v) = 2 - 2e^-l - l e^-l."""
    p = _sparse_params()
    for speed in (2.0, 5.0):
        n = _food_counts(p, speed, days=8, seed=3)
        observed_w = (n >= 1).mean() + (n >= 2).mean()
        w = float(A.expected_offspring(p, speed))
        se = np.sqrt(((n >= 1).astype(int) + (n >= 2)).var() / n.size)
        assert abs(observed_w - w) < 4 * se, (speed, observed_w, w)


def test_optimal_speed_closed_form_matches_numeric():
    for kw in [{}, {"base_cost": 0.5, "speed_cost": 0.1}, {"energy_budget": 60.0}]:
        p = SpeedSelectionParams(**kw)
        res = optimize.minimize_scalar(lambda v: -A.expected_offspring(p, v), bounds=(0.01, 50), method="bounded")
        assert abs(res.x - A.optimal_speed(p)) < 1e-3 * max(1, A.optimal_speed(p))


def test_two_types_follow_replicator_dynamics():
    """Without mutation, the frequency of a fast type follows p' = p W_a / mean(W), averaged over seeds.

    The carrying-capacity cull is trait-blind, so it only adds drift.
    """
    slow, fast = 2.0, 5.0
    p = _sparse_params(
        arena_size=300.0, food_count=1800, carrying_capacity=400, initial_population=200, days=6
    )
    w_slow, w_fast = float(A.expected_offspring(p, slow)), float(A.expected_offspring(p, fast))
    trajectories = []
    for seed in range(6):
        sim = SpeedSelectionSim(p, seed)
        sim.pop.speed[:] = np.where(np.arange(len(sim.pop)) % 2 == 0, slow, fast)
        freq = [0.5]
        for _ in range(p.days):
            sim.end_of_day(sim.step_day())
            freq.append(float(np.isclose(sim.pop.speed, fast).mean()))
        trajectories.append(freq)
    observed = np.mean(trajectories, axis=0)
    predicted = [0.5]
    for _ in range(p.days):
        predicted.append(A.replicator_step(predicted[-1], w_fast, w_slow))
    assert np.max(np.abs(observed - np.asarray(predicted))) < 0.04, (observed, predicted)


@pytest.mark.slow
@pytest.mark.parametrize("start", [2.0, 9.0])
def test_mean_speed_evolves_to_optimum(start):
    """With mutation, mean speed approaches sqrt(b/c) from either side."""
    p = SpeedSelectionParams(
        days=220,
        initial_speed=start,
        mutation_sigma=0.1,
        carrying_capacity=200,
        initial_population=100,
        arena_size=80.0,
        food_count=128,
    )
    sim = SpeedSelectionSim(p, seed=7)
    sim.run(record=False)
    late = np.mean(sim.summary.mean_speed[-40:])
    assert abs(late - A.optimal_speed(p)) / A.optimal_speed(p) < 0.12, late


def test_no_selection_without_variation():
    """All creatures identical and no mutation: the trait never changes."""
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


def test_population_respects_carrying_capacity():
    p = SpeedSelectionParams(days=25, carrying_capacity=60)
    sim = SpeedSelectionSim(p, seed=2)
    sim.run(record=False)
    assert max(sim.summary.population) <= 60
    assert len(sim.pop) <= 60
