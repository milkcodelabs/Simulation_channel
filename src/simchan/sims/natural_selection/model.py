"""Speed-vs-energy natural selection with scarce food, in a walled arena.

Creatures forage in a square arena with solid walls (they bounce off them).
Each creature has one heritable trait, its cruising speed ``v``. Moving fast
sweeps more ground per unit time, but energy burns at
``base_cost + speed_cost * v**2`` per unit time, so a fast creature runs out of
energy (and stops foraging) sooner. Each day:

* at dawn ``food_per_day`` food items appear (uniformly, or in patches) and
  whatever is left at dusk rots, so creatures compete for a fixed supply,
* every creature starts with ``energy_budget`` and forages until it is out of
  energy or the day ends,
* a creature that ate 0 food dies, 1 food survives, 2 or more survives and
  produces one offspring, starting at the parent's position, whose speed is
  ``v * exp(mutation_sigma * N(0, 1))``,
* if the population exceeds ``carrying_capacity`` a uniformly random subset is
  culled down to it. With scarce food this rarely triggers; it is a safety cap.

Because food is shared, a creature's success depends on everyone else's speed:
fast creatures grab food before it runs out. :mod:`.analytic` predicts daily
intake with a mean-field depletion model and the evolutionarily stable speed
from it, and the validation tests compare the sim against both.

The simulation is deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.spatial import cKDTree

from simchan.framedata import FrameData, FrameRecorder


class SpeedSelectionParams(BaseModel):
    """Parameters of the speed-selection model. Units are arbitrary but consistent."""

    model_config = ConfigDict(extra="forbid")

    days: int = Field(60, ge=1, le=5000, description="Number of simulated days (generations).")
    arena_size: float = Field(60.0, gt=0, description="Side length L of the walled square arena.")
    food_per_day: int = Field(90, ge=1, description="Food items that appear each dawn. Leftovers rot at dusk.")
    food_layout: Literal["uniform", "patches"] = Field(
        "uniform", description="'patches' clusters food around a few random centres each day."
    )
    patch_count: int = Field(4, ge=1, description="Number of food patches per day when food_layout is 'patches'.")
    patch_spread: float = Field(5.0, gt=0, description="Std of food positions around a patch centre.")
    sense_radius: float = Field(1.0, gt=0, description="A creature eats any food within this distance of its path.")
    day_length: float = Field(20.0, gt=0, description="Length of one day in time units.")
    dt: float = Field(0.05, gt=0, description="Integration time step.")
    energy_budget: float = Field(20.0, gt=0, description="Energy each creature starts every day with.")
    base_cost: float = Field(1.0, ge=0, description="Energy per unit time spent regardless of speed.")
    speed_cost: float = Field(0.04, ge=0, description="Coefficient c of the c*v^2 movement cost.")
    initial_population: int = Field(40, ge=1)
    initial_speed: float = Field(2.0, gt=0)
    initial_speed_spread: float = Field(0.0, ge=0, description="Lognormal sigma of initial speeds around initial_speed.")
    mutation_sigma: float = Field(0.08, ge=0, description="Lognormal sigma applied to offspring speed.")
    carrying_capacity: int = Field(1000, ge=1, description="Safety cap; scarce food normally limits the population.")
    wander: float = Field(
        0.05, ge=0, description="Stationary std of path curvature (1/length). 0 means straight lines."
    )
    wander_length: float = Field(5.0, gt=0, description="Arc length over which path curvature decorrelates.")
    record_every: int = Field(4, ge=1, description="Record one frame every N integration steps.")

    @model_validator(mode="after")
    def _check(self) -> "SpeedSelectionParams":
        if self.dt > self.day_length:
            raise ValueError("dt must not exceed day_length")
        if self.sense_radius * 4 > self.arena_size:
            raise ValueError("arena_size must be at least 4 * sense_radius")
        return self

    @property
    def area(self) -> float:
        return self.arena_size**2

    @property
    def steps_per_day(self) -> int:
        return int(round(self.day_length / self.dt))


@dataclass
class Population:
    ids: np.ndarray
    pos: np.ndarray  # (n, 2)
    heading: np.ndarray  # (n,)
    curvature: np.ndarray  # (n,) current path curvature, 1/length
    speed: np.ndarray  # (n,)
    parent: np.ndarray  # (n,) parent id, -1 for founders

    def __len__(self) -> int:
        return len(self.ids)

    def take(self, idx: np.ndarray) -> "Population":
        return Population(
            self.ids[idx], self.pos[idx], self.heading[idx], self.curvature[idx], self.speed[idx], self.parent[idx]
        )

    @staticmethod
    def concat(a: "Population", b: "Population") -> "Population":
        return Population(
            np.concatenate([a.ids, b.ids]),
            np.concatenate([a.pos, b.pos]),
            np.concatenate([a.heading, b.heading]),
            np.concatenate([a.curvature, b.curvature]),
            np.concatenate([a.speed, b.speed]),
            np.concatenate([a.parent, b.parent]),
        )


@dataclass
class DayResult:
    food_eaten: np.ndarray  # per creature, aligned with the population at day start
    forage_time: np.ndarray
    food_left: int


@dataclass
class DaySummary:
    population: list[int] = field(default_factory=list)
    mean_speed: list[float] = field(default_factory=list)
    std_speed: list[float] = field(default_factory=list)
    births: list[int] = field(default_factory=list)
    deaths: list[int] = field(default_factory=list)
    culled: list[int] = field(default_factory=list)
    mean_food: list[float] = field(default_factory=list)
    food_left: list[int] = field(default_factory=list)


def forage_time(p: SpeedSelectionParams, v: np.ndarray | float) -> np.ndarray:
    """Time until a creature of speed v runs out of energy, capped at the day length."""
    v = np.asarray(v, dtype=float)
    burn = p.base_cost + p.speed_cost * v**2
    with np.errstate(divide="ignore"):
        t = np.where(burn > 0, p.energy_budget / np.where(burn > 0, burn, 1.0), np.inf)
    return np.minimum(t, p.day_length)


def reflect(pos: np.ndarray, heading: np.ndarray, curvature: np.ndarray, L: float) -> None:
    """Bounce off the walls of [0, L]^2 in place (specular reflection)."""
    for axis in (0, 1):
        x = pos[:, axis]
        low, high = x < 0, x > L
        hit = low | high
        if not hit.any():
            continue
        x[low] = -x[low]
        x[high] = 2 * L - x[high]
        # Mirror the heading across the wall; curvature flips with the mirror image.
        heading[hit] = (np.pi - heading[hit]) if axis == 0 else -heading[hit]
        heading[hit] %= 2 * np.pi
        curvature[hit] = -curvature[hit]


def wander_step(
    heading: np.ndarray, curvature: np.ndarray, ds: np.ndarray, p: SpeedSelectionParams, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly curving paths.

    Curvature is an Ornstein-Uhlenbeck process in arc length, clipped so the
    turning radius never drops below ``2 * sense_radius``. Paths therefore
    never fold back onto ground they have just swept. Because the process runs
    in arc length, the shape of a path does not depend on speed, so the area a
    creature sweeps depends only on how far it travels (see
    :func:`simchan.sims.natural_selection.analytic.coverage_curve`).
    """
    decay = np.exp(-ds / p.wander_length)
    noise = p.wander * np.sqrt(1 - decay**2) * rng.standard_normal(len(ds))
    k = np.clip(curvature * decay + noise, -0.5 / p.sense_radius, 0.5 / p.sense_radius)
    return (heading + k * ds) % (2 * np.pi), k


class SpeedSelectionSim:
    """Run the model. Use :meth:`run` for a whole experiment or :meth:`step_day` for one day."""

    def __init__(self, params: SpeedSelectionParams, seed: int):
        self.p = params
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        L = params.arena_size
        n = params.initial_population
        speeds = params.initial_speed * np.exp(params.initial_speed_spread * self.rng.standard_normal(n))
        self.pop = Population(
            ids=np.arange(n, dtype=np.int64),
            pos=self.rng.uniform(0, L, size=(n, 2)),
            heading=self.rng.uniform(0, 2 * np.pi, size=n),
            curvature=np.zeros(n),
            speed=speeds,
            parent=np.full(n, -1, dtype=np.int64),
        )
        self.next_id = n
        self.next_food_id = 0
        self.day = 0
        self.summary = DaySummary()

    # ------------------------------------------------------------------ food
    def _spawn_food(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.p
        L, m = p.arena_size, p.food_per_day
        if p.food_layout == "uniform":
            pos = self.rng.uniform(0, L, size=(m, 2))
        else:
            centres = self.rng.uniform(0.15 * L, 0.85 * L, size=(p.patch_count, 2))
            which = self.rng.integers(0, p.patch_count, size=m)
            pos = centres[which] + self.rng.normal(0, p.patch_spread, size=(m, 2))
            # Fold stray items back inside the walls.
            pos = np.abs(pos)
            pos = np.where(pos > L, 2 * L - pos, pos)
            pos = np.clip(pos, 0, L)
        ids = np.arange(self.next_food_id, self.next_food_id + m, dtype=np.int64)
        self.next_food_id += m
        return pos, ids

    # ------------------------------------------------------------------ physics
    def forage_time(self, speed: np.ndarray) -> np.ndarray:
        return forage_time(self.p, speed)

    def _eat(
        self, start: np.ndarray, step: np.ndarray, active: np.ndarray, food: np.ndarray, alive: np.ndarray
    ) -> list[tuple[int, int]]:
        """Return (creature, food index) pairs eaten this step.

        A food item is eaten when its distance to the creature's straight path
        segment ``start -> start + step`` is at most ``sense_radius``. If several
        creatures reach one food item in the same step, the one that reaches it
        earliest along its segment wins.
        """
        R = self.p.sense_radius
        idx = np.flatnonzero(active)
        live = np.flatnonzero(alive)
        if idx.size == 0 or live.size == 0:
            return []
        seg = step[idx]
        seg_len = np.linalg.norm(seg, axis=1)
        mid = start[idx] + 0.5 * seg
        tree = cKDTree(food[live])
        cands = tree.query_ball_point(mid, r=R + 0.5 * seg_len + 1e-9, return_sorted=False)
        lens = np.fromiter((len(c) for c in cands), dtype=np.int64, count=len(cands))
        if lens.sum() == 0:
            return []
        ci = np.repeat(np.arange(len(idx)), lens)
        fi = live[np.fromiter((f for c in cands for f in c), dtype=np.int64, count=int(lens.sum()))]
        d = food[fi] - start[idx][ci]
        s = seg[ci]
        ss = np.einsum("ij,ij->i", s, s)
        t = np.clip(np.einsum("ij,ij->i", d, s) / np.where(ss > 0, ss, 1.0), 0.0, 1.0)
        closest = d - t[:, None] * s
        hit = np.einsum("ij,ij->i", closest, closest) <= R * R
        if not hit.any():
            return []
        ci, fi, t = ci[hit], fi[hit], t[hit]
        # Earliest arrival wins each contested food item; tie-break by random key.
        key = t + 1e-12 * self.rng.random(t.size)
        order = np.lexsort((key, fi))
        fi_sorted = fi[order]
        first = np.ones(fi_sorted.size, dtype=bool)
        first[1:] = fi_sorted[1:] != fi_sorted[:-1]
        win = order[first]
        return list(zip(idx[ci[win]].tolist(), fi[win].tolist()))

    def _wander(self, pop: Population, ds: np.ndarray) -> None:
        pop.heading, pop.curvature = wander_step(pop.heading, pop.curvature, ds, self.p, self.rng)

    # ------------------------------------------------------------------ one day
    def step_day(self, recorder: FrameRecorder | None = None) -> DayResult:
        p = self.p
        pop = self.pop
        n = len(pop)
        steps = p.steps_per_day
        dt = p.dt
        tau = self.forage_time(pop.speed)
        eaten = np.zeros(n, dtype=np.int64)
        food, food_ids = self._spawn_food()
        alive = np.ones(len(food), dtype=bool)
        for k in range(steps):
            t0 = k * dt
            # Fraction of this step the creature still has energy for.
            frac = np.clip((tau - t0) / dt, 0.0, 1.0)
            active = frac > 0
            step = (pop.speed * dt * frac)[:, None] * np.stack([np.cos(pop.heading), np.sin(pop.heading)], axis=1)
            pairs = self._eat(pop.pos, step, active, food, alive)
            if pairs:
                c, f = zip(*pairs)
                np.add.at(eaten, np.asarray(c), 1)
                alive[np.asarray(f)] = False
            pop.pos = pop.pos + step
            reflect(pop.pos, pop.heading, pop.curvature, p.arena_size)
            if p.wander > 0:
                self._wander(pop, pop.speed * dt * frac)
            if recorder is not None and (k % p.record_every == 0 or k == steps - 1):
                recorder.add_frame(
                    day=self.day,
                    time=t0 + dt,
                    groups={
                        "agent": {
                            "id": pop.ids,
                            "x": pop.pos[:, 0],
                            "y": pop.pos[:, 1],
                            "heading": pop.heading,
                            "speed": pop.speed,
                            "active": (tau > t0 + dt).astype(np.int8),
                            "eaten": eaten,
                        },
                        # Fixed-size table per day: row j is the same food slot all day.
                        "food": {"id": food_ids, "x": food[:, 0], "y": food[:, 1], "alive": alive.astype(np.int8)},
                    },
                )
        return DayResult(food_eaten=eaten, forage_time=tau, food_left=int(alive.sum()))

    def end_of_day(self, result: DayResult) -> None:
        """Apply survival, reproduction and the carrying-capacity cull."""
        p = self.p
        pop = self.pop
        eaten = result.food_eaten
        survive = eaten >= 1
        reproduce = eaten >= 2
        parents = pop.take(np.flatnonzero(reproduce))
        k = len(parents)
        kids = Population(
            ids=np.arange(self.next_id, self.next_id + k, dtype=np.int64),
            # Offspring bud off at the parent's spot and leave in a new direction.
            pos=parents.pos.copy(),
            heading=self.rng.uniform(0, 2 * np.pi, size=k),
            curvature=np.zeros(k),
            speed=parents.speed * np.exp(p.mutation_sigma * self.rng.standard_normal(k)),
            parent=parents.ids.copy(),
        )
        self.next_id += k
        new = Population.concat(pop.take(np.flatnonzero(survive)), kids)
        culled = 0
        if len(new) > p.carrying_capacity:
            keep = np.sort(self.rng.choice(len(new), size=p.carrying_capacity, replace=False))
            culled = len(new) - p.carrying_capacity
            new = new.take(keep)
        s = self.summary
        s.population.append(len(pop))
        s.mean_speed.append(float(pop.speed.mean()) if len(pop) else float("nan"))
        s.std_speed.append(float(pop.speed.std()) if len(pop) else float("nan"))
        s.births.append(int(k))
        s.deaths.append(int((~survive).sum()))
        s.culled.append(int(culled))
        s.mean_food.append(float(eaten.mean()) if len(pop) else float("nan"))
        s.food_left.append(result.food_left)
        self.pop = new
        self.day += 1

    def run(self, record: bool = True) -> FrameData | None:
        recorder = FrameRecorder() if record else None
        for _ in range(self.p.days):
            if len(self.pop) == 0:
                break
            res = self.step_day(recorder)
            self.end_of_day(res)
        if recorder is None:
            return None
        s = self.summary
        return recorder.finish(
            meta={
                "sim": "natural_selection.speed",
                "seed": self.seed,
                "params": self.p.model_dump(),
                "days_run": self.day,
                "day_length": self.p.day_length,
                "bounds": [[0.0, self.p.arena_size], [0.0, self.p.arena_size]],
            },
            series={
                "day_population": np.asarray(s.population),
                "day_mean_speed": np.asarray(s.mean_speed),
                "day_std_speed": np.asarray(s.std_speed),
                "day_births": np.asarray(s.births),
                "day_deaths": np.asarray(s.deaths),
                "day_culled": np.asarray(s.culled),
                "day_mean_food": np.asarray(s.mean_food),
                "day_food_left": np.asarray(s.food_left),
            },
        )


def run(params: SpeedSelectionParams | dict, seed: int) -> FrameData:
    """Entry point used by the sim registry."""
    if not isinstance(params, SpeedSelectionParams):
        params = SpeedSelectionParams.model_validate(params)
    data = SpeedSelectionSim(params, seed).run(record=True)
    assert data is not None
    return data
