"""Closed-form predictions for the speed-selection model, used by the validation tests.

Derivation (2D, food density rho, sense radius R, straight-line motion):
a creature moving at speed v for time tau sweeps a strip of area
``2 R v tau`` plus the disk ``pi R^2`` it starts in. Food is uniformly
distributed and respawns uniformly when eaten, so the number of food items
in that area is Poisson with mean

    lambda(v) = rho * 2 R v tau(v),   tau(v) = min(T, E0 / (b + c v^2)),

plus rho * pi R^2 on a creature's first day only (see expected_food). The
strip formula stays exact for curved paths as long as the turning radius
exceeds R and the path does not cross itself, which the model's wander
process guarantees almost always.

Fate rule: 0 food -> die, 1 -> survive, >=2 -> survive and one offspring. So
the expected number of individuals a creature contributes to the next day is

    W(v) = P(n >= 1) + P(n >= 2) = 2 - 2 e^{-lambda} - lambda e^{-lambda},

which increases with lambda, so selection maximises v * tau(v). Where the
creature runs out of energy before the day ends, v * tau(v) = E0 v / (b + c v^2),
which peaks at v = sqrt(b / c).
"""

from __future__ import annotations

import numpy as np

from .model import SpeedSelectionParams


def forage_time(p: SpeedSelectionParams, v: np.ndarray | float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    burn = p.base_cost + p.speed_cost * v**2
    with np.errstate(divide="ignore"):
        t = np.where(burn > 0, p.energy_budget / np.where(burn > 0, burn, 1.0), np.inf)
    return np.minimum(t, p.day_length)


def expected_food(p: SpeedSelectionParams, v: np.ndarray | float, first_day: bool = False) -> np.ndarray:
    """Mean food eaten in one day.

    On a creature's first day it also eats whatever lies in the disk it starts
    in. On later days that disk is the end cap of yesterday's path, which it
    already emptied, so only the strip counts.
    """
    R = p.sense_radius
    disk = np.pi * R**2 if first_day else 0.0
    return p.food_density * (disk + 2 * R * np.asarray(v, dtype=float) * forage_time(p, v))


def expected_offspring(p: SpeedSelectionParams, v: np.ndarray | float, first_day: bool = False) -> np.ndarray:
    """W(v): expected survivors-plus-offspring per creature, before the neutral cull."""
    lam = expected_food(p, v, first_day)
    return 2 - 2 * np.exp(-lam) - lam * np.exp(-lam)


def optimal_speed(p: SpeedSelectionParams) -> float:
    """Speed that maximises W(v).

    If even the slowest creatures run out of energy before the day ends
    (E0/T <= b), the optimum is sqrt(b/c). Otherwise speeds below
    v_T = sqrt((E0/T - b)/c) forage all day, and W rises with v up to v_T, so
    the optimum is max(sqrt(b/c), v_T).
    """
    if p.speed_cost == 0:
        return float("inf")
    v_energy = np.sqrt(p.base_cost / p.speed_cost)
    excess = p.energy_budget / p.day_length - p.base_cost
    v_t = np.sqrt(excess / p.speed_cost) if excess > 0 else 0.0
    return float(max(v_energy, v_t))


def replicator_step(p_freq: float, w_a: float, w_b: float) -> float:
    """Next-day frequency of type A under deterministic selection (infinite population)."""
    mean = p_freq * w_a + (1 - p_freq) * w_b
    return p_freq * w_a / mean
