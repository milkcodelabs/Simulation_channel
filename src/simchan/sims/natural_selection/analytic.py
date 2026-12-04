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


# ---------------------------------------------------------------------------
# Bounded-arena theory: swept area from the real geometry
# ---------------------------------------------------------------------------
#
# The strip formula 2 R v t assumes every bit of ground a creature sweeps is
# new and inside the arena. In a walled arena neither is quite true: part of
# the sensing disk hangs over the wall near a bounce, the strips before and
# after a bounce overlap, and a long curving path sometimes crosses itself.
# Measured against the sim, that costs about 5% of the sweep at the default
# settings, more for fast creatures (longer paths), and it is what made the
# first mean-field model overestimate the evolved speed (12 vs about 10).
#
# The fix is to use the expected *unique* area U(l) a creature has swept after
# travelling a path length l. U is pure geometry: it depends on the arena, the
# sense radius and the wander process (which runs in arc length), not on speed,
# food or other creatures. coverage_curve() measures it once by rasterising
# paths drawn with the sim's own motion rules. With it, the chance that a food
# item at a random point is still uneaten by creature j at time t is
# U(v_j t)/A, and creature i's expected meals are
#
#     lambda_i = rho0 * [ U(0) + integral_0^tau_i  v_i U'(v_i t) * prod_{j != i} (1 - U(v_j min(t, tau_j)) / A) dt ]
#
# (food it sweeps is new to it, and must have escaped every other creature).

from functools import lru_cache  # noqa: E402

from .model import reflect, wander_step  # noqa: E402


@lru_cache(maxsize=16)
def _coverage_cached(L: float, R: float, wander: float, wander_length: float, l_max: float, n_paths: int, seed: int):
    from .model import SpeedSelectionParams as _P

    p = _P(arena_size=L, sense_radius=R, wander=wander, wander_length=wander_length)
    rng = np.random.default_rng(seed)
    h = R / 8.0  # raster cell size
    n_cells = int(np.ceil(L / h))
    ds = 0.15 * R  # path step between stamped disks; disk-chain area error < 0.2%
    r_cells = int(np.ceil(R / h))
    oy, ox = np.mgrid[-r_cells : r_cells + 1, -r_cells : r_cells + 1]
    pos = rng.uniform(0, L, size=(n_paths, 2))
    heading = rng.uniform(0, 2 * np.pi, size=n_paths)
    curvature = np.zeros(n_paths)
    covered = np.zeros((n_paths, n_cells * n_cells), dtype=bool)
    steps = int(np.ceil(l_max / ds))
    lengths = np.arange(steps + 1) * ds
    area = np.zeros(steps + 1)
    rows = np.arange(n_paths)[:, None]

    def stamp(pos):
        cx = np.floor(pos[:, 0] / h).astype(int)[:, None] + ox.ravel()[None, :]
        cy = np.floor(pos[:, 1] / h).astype(int)[:, None] + oy.ravel()[None, :]
        # Cell centres within R of the creature, and inside the arena.
        dx = (cx + 0.5) * h - pos[:, :1]
        dy = (cy + 0.5) * h - pos[:, 1:]
        ok = (dx * dx + dy * dy <= R * R) & (cx >= 0) & (cx < n_cells) & (cy >= 0) & (cy < n_cells)
        idx = np.where(ok, cy * n_cells + cx, 0)
        covered[np.broadcast_to(rows, idx.shape)[ok], idx[ok]] = True

    stamp(pos)
    area[0] = covered.sum() / n_paths * h * h
    step_len = np.full(n_paths, ds)
    for k in range(1, steps + 1):
        pos = pos + ds * np.stack([np.cos(heading), np.sin(heading)], axis=1)
        reflect(pos, heading, curvature, L)
        if wander > 0:
            heading, curvature = wander_step(heading, curvature, step_len, p, rng)
        stamp(pos)
        area[k] = covered.sum() / n_paths * h * h
    return lengths, area


def coverage_curve(p: SpeedSelectionParams, l_max: float | None = None, n_paths: int = 400, seed: int = 0):
    """Expected unique area U(l) swept inside the arena after path length l (arrays l, U)."""
    if l_max is None:
        l_max = float(np.max(np.linspace(0.05, 40, 400) * forage_time(p, np.linspace(0.05, 40, 400)))) * 1.05
    return _coverage_cached(
        float(p.arena_size), float(p.sense_radius), float(p.wander), float(p.wander_length), round(l_max, 3), n_paths, seed
    )


class _Coverage:
    def __init__(self, p: SpeedSelectionParams):
        self.l, U = coverage_curve(p)
        # The rasterised curve is noisy at small scales, and the ESS depends on its
        # derivative, so fit a smooth curve: U(l) = U0 + polynomial in l (degree 4).
        coef = np.polyfit(self.l, U - U[0], 4)
        coef[-1] = 0.0
        self.U = U[0] + np.polyval(coef, self.l)
        self.dU = np.polyval(np.polyder(coef), self.l)

    def U_at(self, l):
        return np.interp(l, self.l, self.U)

    def dU_at(self, l):
        return np.interp(l, self.l, self.dU)


def bounded_intake(p: SpeedSelectionParams, speeds: np.ndarray, n_t: int = 600) -> np.ndarray:
    """Expected meals per creature using the measured coverage curve (see the section comment)."""
    speeds = np.asarray(speeds, dtype=float)
    cov = _Coverage(p)
    A = p.area
    rho0 = p.food_per_day / A
    tau = forage_time(p, speeds)
    uniq, inverse = np.unique(speeds, return_inverse=True)
    counts = np.bincount(inverse)
    t = np.linspace(0, float(tau.max()), n_t)
    # log of prod over all creatures of (1 - U_j/A), grouped by speed
    U_groups = np.stack([cov.U_at(v * np.minimum(t, float(forage_time(p, v)))) for v in uniq])
    log_surv_groups = np.log(np.clip(1 - U_groups / A, 1e-12, 1))
    log_surv_all = (counts[:, None] * log_surv_groups).sum(axis=0)
    out = np.empty(len(uniq))
    for g, v in enumerate(uniq):
        tg = float(forage_time(p, v))
        others = np.exp(log_surv_all - log_surv_groups[g])  # exclude the creature itself
        rate = v * cov.dU_at(v * t) * others * (t <= tg)
        out[g] = rho0 * (cov.U[0] + np.trapezoid(rate, t))
    return out[inverse]


def bounded_mutant_intake(p: SpeedSelectionParams, v_m: float, v_r: float, N: float, n_t: int = 800) -> float:
    """Meals of one creature of speed v_m among N residents of speed v_r (N may be fractional)."""
    cov = _Coverage(p)
    A = p.area
    rho0 = p.food_per_day / A
    tau_m, tau_r = float(forage_time(p, v_m)), float(forage_time(p, v_r))
    t = np.linspace(0, tau_m, n_t)
    others = np.clip(1 - cov.U_at(v_r * np.minimum(t, tau_r)) / A, 1e-12, 1) ** N
    rate = v_m * cov.dU_at(v_m * t) * others
    return float(rho0 * (cov.U[0] + np.trapezoid(rate, t)))


def bounded_equilibrium_population(p: SpeedSelectionParams, v: float) -> float:
    """Residents of speed v replace themselves exactly (W = 1), capped by carrying capacity."""
    f = lambda N: bounded_mutant_intake(p, v, v, max(N - 1, 0.0)) - LAMBDA_REPLACEMENT  # noqa: E731
    lo, hi = 1.0, float(p.carrying_capacity)
    if f(hi) > 0:
        return hi
    if f(lo) < 0:
        return 0.0
    return float(optimize.brentq(f, lo, hi, xtol=1e-3))


def bounded_ess_speed(p: SpeedSelectionParams, lo: float = 2.0, hi: float = 25.0) -> float:
    """Evolutionarily stable speed using the bounded-arena coverage theory."""

    def gradient(v: float) -> float:
        N = bounded_equilibrium_population(p, v)
        h = 0.02 * v
        return bounded_mutant_intake(p, v + h, v, N - 1) - bounded_mutant_intake(p, v - h, v, N - 1)

    return float(optimize.brentq(gradient, lo, hi, xtol=1e-3))


def _grid_intake(p: SpeedSelectionParams, cov: _Coverage, grid: np.ndarray, counts: np.ndarray, n_t: int = 400):
    """bounded_intake for a population given as (fractional) counts on a speed grid."""
    A = p.area
    rho0 = p.food_per_day / A
    taus = forage_time(p, grid)
    t = np.linspace(0, float(taus.max()), n_t)
    U = cov.U_at(grid[:, None] * np.minimum(t[None, :], taus[:, None]))
    log_s = np.log(np.clip(1 - U / A, 1e-12, 1))
    log_all = (counts[:, None] * log_s).sum(axis=0)
    rate = grid[:, None] * cov.dU_at(grid[:, None] * t[None, :]) * (t[None, :] <= taus[:, None])
    # Exclude the focal creature's own sweep from the survival product.
    integrand = rate * np.exp(log_all[None, :] - log_s)
    return rho0 * (cov.U[0] + np.trapezoid(integrand, t, axis=1))


def evolve_distribution(
    p: SpeedSelectionParams,
    generations: int = 1500,
    grid: np.ndarray | None = None,
    start: float | None = None,
    N0: float | None = None,
) -> dict:
    """Deterministic mean-field evolution of the whole speed distribution (infinite-population limit).

    Each generation: intake for every speed on the grid given the current
    population (bounded-arena theory), fitness W(lambda) from the fate rule,
    selection, then lognormal mutation with the sim's mutation_sigma. Because
    intake depends on everyone else's speed, the population need not settle
    on a single speed: when the sprinters run out of energy early, slower
    creatures can keep foraging the leftovers alone, so a spread of speeds
    persists. This predicts the mean speed the sim actually evolves to.
    """
    cov = _Coverage(p)
    grid = np.geomspace(1.0, 30.0, 120) if grid is None else grid
    logg = np.log(grid)
    start = p.initial_speed if start is None else start
    x = np.exp(-0.5 * ((logg - np.log(start)) / 0.05) ** 2)
    x /= x.sum()
    N = float(p.initial_population if N0 is None else N0)
    # Mutation kernel on the log grid.
    d = logg[:, None] - logg[None, :]
    sig = max(p.mutation_sigma, 1e-3)
    K = np.exp(-0.5 * (d / sig) ** 2)
    K /= K.sum(axis=0, keepdims=True)
    means, sizes = [], []
    for _ in range(generations):
        lam = _grid_intake(p, cov, grid, N * x)
        e = np.exp(-lam)
        survive = 1 - e
        birth = 1 - e - lam * e
        new = x * survive + K @ (x * birth)
        total = new.sum()
        N = min(N * total, float(p.carrying_capacity))
        x = new / total
        means.append(float((x * grid).sum()))
        sizes.append(N)
    return {"grid": grid, "dist": x, "N": N, "mean": means[-1], "means": np.array(means), "sizes": np.array(sizes)}
