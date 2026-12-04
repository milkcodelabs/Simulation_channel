"""Predictions for the speed-selection model, used by the validation tests.

Swept area. A creature moving at speed v for time tau sweeps a strip of area
``2 R v tau`` (plus the disk ``pi R^2`` it starts in, which it eats at dawn).
This holds for curved paths as long as the turning radius exceeds R and the
path does not cross itself, which the model's wander process ensures almost
always. Wall bounces fold the strip and lose a little area (order R^2 per
bounce), which the tests bound.

Mean-field depletion. Food appears uniformly at dawn (F0 items in area A) and
is not replaced. Treating creatures as sampling the arena independently, the
food count obeys

    dF/dt = -F(t) * S(t) / A,     S(t) = sum over still-active creatures of 2 R v_i,

so F is piecewise exponential between the times creatures run out of energy,
and creature i expects to eat ``(2 R v_i / A) * integral_0^tau_i F dt`` items
(plus its share of the dawn disk). See :func:`mean_field_intake`.

Fate rule: 0 food -> die, 1 -> survive, >=2 -> survive and one offspring, so
a creature with Poisson(lambda) meals contributes on average

    W(lambda) = 2 - 2 e^{-lambda} - lambda e^{-lambda}

to the next day. Population equilibrium is where residents have W = 1.

Evolutionarily stable speed. In a resident population of speed v at
equilibrium size, a rare mutant of speed v' collects
``(2 R v'/A) * integral_0^{tau(v')} F_resident dt``. The selection gradient
d lambda_mutant / d v' at v' = v is proportional to

    (1 - e^{-k tau}) / k + v tau'(v) e^{-k tau},     k = N 2 R v / A,

and the evolutionarily stable speed (ESS) is where it vanishes. Without
competition (k -> 0) this gives the energy-efficiency optimum sqrt(b/c); with
competition the ESS is faster, because food eaten early is food rivals cannot
get.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from .model import SpeedSelectionParams, forage_time

__all__ = [
    "forage_time",
    "expected_offspring_from_food",
    "efficient_speed",
    "mean_field_intake",
    "sparse_intake",
    "equilibrium_population",
    "ess_speed",
    "LAMBDA_REPLACEMENT",
]


def expected_offspring_from_food(lam: np.ndarray | float) -> np.ndarray:
    lam = np.asarray(lam, dtype=float)
    return 2 - 2 * np.exp(-lam) - lam * np.exp(-lam)


# Mean meals per day at which a creature exactly replaces itself (W = 1).
LAMBDA_REPLACEMENT = float(optimize.brentq(lambda x: expected_offspring_from_food(x) - 1, 0.01, 10))


def efficient_speed(p: SpeedSelectionParams) -> float:
    """Speed that maximises ground swept per day, v * tau(v): the optimum without competition.

    If creatures run out of energy before dusk (E0/T <= b) this is sqrt(b/c);
    otherwise speeds below v_T = sqrt((E0/T - b)/c) forage all day, and the
    optimum is max(sqrt(b/c), v_T).
    """
    if p.speed_cost == 0:
        return float("inf")
    v_energy = np.sqrt(p.base_cost / p.speed_cost)
    excess = p.energy_budget / p.day_length - p.base_cost
    v_t = np.sqrt(excess / p.speed_cost) if excess > 0 else 0.0
    return float(max(v_energy, v_t))


def sparse_intake(p: SpeedSelectionParams, v: np.ndarray | float, food_density: float) -> np.ndarray:
    """Expected meals for a lone creature when depletion is negligible."""
    R = p.sense_radius
    v = np.asarray(v, dtype=float)
    return food_density * (np.pi * R**2 + 2 * R * v * forage_time(p, v))


def mean_field_intake(p: SpeedSelectionParams, speeds: np.ndarray, food: float | None = None) -> np.ndarray:
    """Expected meals per creature in one day for a population with these speeds."""
    speeds = np.asarray(speeds, dtype=float)
    A, R = p.area, p.sense_radius
    F0 = float(p.food_per_day if food is None else food)
    n = speeds.size
    if n == 0:
        return speeds
    disk = np.pi * R**2 / A
    # Dawn: each creature eats what lies in its starting disk.
    disk_share = F0 * disk
    F = F0 * max(0.0, 1.0 - n * disk)
    s = 2 * R * speeds
    tau = forage_time(p, speeds)
    order = np.argsort(tau)
    integral_until = np.zeros(n)  # integral of F from 0 to tau_i
    t_prev, acc = 0.0, 0.0
    active_rate = s.sum() / A
    for i in order:
        dt = tau[i] - t_prev
        if dt > 0:
            if active_rate > 0:
                acc += F * (1 - np.exp(-active_rate * dt)) / active_rate
                F *= np.exp(-active_rate * dt)
            else:
                acc += F * dt
            t_prev = tau[i]
        integral_until[i] = acc
        active_rate -= s[i] / A
        active_rate = max(active_rate, 0.0)
    return disk_share + s / A * integral_until


def _resident_lambda(p: SpeedSelectionParams, v: float, N: float) -> float:
    A, R = p.area, p.sense_radius
    F0 = p.food_per_day * max(0.0, 1 - N * np.pi * R**2 / A)
    k = N * 2 * R * v / A
    tau = float(forage_time(p, v))
    return p.food_per_day * np.pi * R**2 / A + F0 / N * (1 - np.exp(-k * tau))


def equilibrium_population(p: SpeedSelectionParams, v: float) -> float:
    """Population size at which residents of speed v exactly replace themselves (capped by carrying capacity)."""
    f = lambda N: _resident_lambda(p, v, N) - LAMBDA_REPLACEMENT  # noqa: E731
    lo, hi = 1e-6, float(p.carrying_capacity)
    if f(hi) > 0:
        return hi
    if f(lo) < 0:
        return 0.0
    return float(optimize.brentq(f, lo, hi))


def _gradient(p: SpeedSelectionParams, v: float) -> float:
    N = equilibrium_population(p, v)
    k = N * 2 * p.sense_radius * v / p.area
    tau = float(forage_time(p, v))
    h = 1e-5 * v
    dtau = (float(forage_time(p, v + h)) - float(forage_time(p, v - h))) / (2 * h)
    first = tau if k == 0 else (1 - np.exp(-k * tau)) / k
    return first + v * dtau * np.exp(-k * tau)


def ess_speed(p: SpeedSelectionParams, lo: float = 0.2, hi: float = 40.0) -> float:
    """Evolutionarily stable speed under mean-field competition (see module docstring)."""
    return float(optimize.brentq(lambda v: _gradient(p, v), lo, hi))
