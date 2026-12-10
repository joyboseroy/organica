"""Organica v0.1: genetically identical creatures with two stores of experience.

Each creature lives on its own small torus of objects. It senses the four
neighbouring cells, steps into one, and eats whatever is there. It carries
  habit   linear weights over the object's features (delta rule)
  memory  either a ring buffer of episodes or a sparse distributed memory
and a hunger level that changes how willing it is to try things.
All creatures are simulated together as NumPy arrays.

What is hand-designed: the senses, the two learning rules, the way hunger enters
choice, and the fixed mixing weight `lam` between habit and memory.
What is not: which things a creature comes to approach or avoid.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Config:
    n_types: int = 24
    n_features: int = 48
    active: int = 6          # active features per object, in rank order
    rank_ratio: float = 0.8  # weight of each successive rank
    grid: int = 10
    n_objects: int = 25
    memory: str = "episodic"  # "episodic", "sdm" or "none"
    capacity: int = 64        # episodes, or SDM hard locations
    sdm_active: int = 8
    lam: float = 0.5          # share of memory in the value estimate
    habit_lr: float = 0.1
    sdm_lr: float = 0.2
    tau: float = 0.25         # softmax temperature
    hunger_gain: float = 0.3
    noise: float = 0.1        # probability that a meal's outcome is flipped
    turnover: float = 0.0  # chance per step that one random cell, if occupied, gets a new object


class Genome:
    """Everything creatures share: object codes and memory addressing."""

    def __init__(self, cfg, seed):
        rng = np.random.default_rng([seed, 1])
        x = np.zeros((cfg.n_types, cfg.n_features))
        for t in range(cfg.n_types):
            idx = rng.choice(cfg.n_features, cfg.active, replace=False)
            x[t, idx] = cfg.rank_ratio ** np.arange(cfg.active)
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.sim = np.clip(self.x @ self.x.T, 0, None) ** 8  # sharp episodic match
        if cfg.memory == "sdm":
            hard = rng.random((cfg.capacity, cfg.n_features))
            score = self.x @ hard.T
            top = np.argsort(-score, axis=1)[:, :cfg.sdm_active]
            self.phi = np.zeros((cfg.n_types, cfg.capacity))
            w = cfg.rank_ratio ** np.arange(cfg.sdm_active)
            for t in range(cfg.n_types):
                self.phi[t, top[t]] = w / w.sum()


class Creatures:
    def __init__(self, cfg, genome, n):
        self.cfg, self.g, self.n = cfg, genome, n
        self.w = np.zeros((n, cfg.n_features))
        self.energy = np.full(n, 0.5)
        if cfg.memory == "episodic":
            self.buf_t = np.full((n, cfg.capacity), -1)
            self.buf_r = np.zeros((n, cfg.capacity))
            self.ptr = np.zeros(n, dtype=int)
            self.msum = np.zeros((n, cfg.n_types))  # outcomes held, per type
            self.mcnt = np.zeros((n, cfg.n_types))
        elif cfg.memory == "sdm":
            self.c = np.zeros((n, cfg.capacity))
            self.written = np.zeros((n, cfg.capacity))

    def values(self):
        """Value of every object type for every creature, shape (n, n_types)."""
        habit = self.w @ self.g.x.T
        if self.cfg.memory == "none":
            return habit
        if self.cfg.memory == "episodic":
            den = self.mcnt @ self.g.sim
            mem = (self.msum @ self.g.sim) / np.maximum(den, 1e-12)
            conf = np.minimum(den, 1.0)
        else:
            den = (self.written * 1.0) @ self.g.phi.T
            mem = (self.c * self.written) @ self.g.phi.T / np.maximum(den, 1e-12)
            conf = den
        k = self.cfg.lam * conf  # no memory of it: fall back on habit
        return (1 - k) * habit + k * mem

    def learn(self, who, types, r):
        cfg = self.cfg
        x = self.g.x[types]
        err = r - np.sum(self.w[who] * x, axis=1)
        self.w[who] += cfg.habit_lr * err[:, None] * x
        if cfg.memory == "episodic":
            p = self.ptr[who]
            old_t, old_r = self.buf_t[who, p], self.buf_r[who, p]
            full = old_t >= 0
            self.msum[who[full], old_t[full]] -= old_r[full]
            self.mcnt[who[full], old_t[full]] -= 1
            self.buf_t[who, p], self.buf_r[who, p] = types, r
            self.msum[who, types] += r
            self.mcnt[who, types] += 1
            self.ptr[who] = (p + 1) % cfg.capacity
        elif cfg.memory == "sdm":
            phi = self.g.phi[types]
            on = phi > 0
            self.c[who] += cfg.sdm_lr * (r[:, None] - self.c[who]) * on
            self.written[who] = np.maximum(self.written[who], on)

    def approach(self):
        """Behavioural phenotype: probability of taking each type over an empty
        cell, at half energy, with no learning. Reading it changes nothing."""
        return 1 / (1 + np.exp(-self.values() / self.cfg.tau))


MEMORY_FIELDS = {"episodic": ["buf_t", "buf_r", "ptr", "msum", "mcnt"],
                 "sdm": ["c", "written"], "none": []}


def with_memory_from(creatures, donor_index, scramble_rng=None):
    """Copy of the population in which creature i has the memory of donor_index[i].
    With scramble_rng, the donor's contents are also attached to the wrong keys."""
    cfg = creatures.cfg
    out = Creatures(cfg, creatures.g, creatures.n)
    out.w, out.energy = creatures.w.copy(), creatures.energy.copy()
    for f in MEMORY_FIELDS[cfg.memory]:
        setattr(out, f, getattr(creatures, f)[donor_index].copy())
    if scramble_rng is not None:
        if cfg.memory == "episodic":
            perm = scramble_rng.permutation(cfg.n_types)
            out.msum, out.mcnt = out.msum[:, perm], out.mcnt[:, perm]
        elif cfg.memory == "sdm":
            perm = scramble_rng.permutation(cfg.capacity)
            out.c, out.written = out.c[:, perm], out.written[:, perm]
    return out


class World:
    """One torus per creature. valence[i, t] is what type t does to creature i."""

    def __init__(self, cfg, valence, present, rng):
        self.cfg, self.valence, self.present, self.rng = cfg, valence, present, rng
        n = len(valence)
        cells = cfg.grid ** 2
        self.cells = np.full((n, cells), -1)
        for i in range(n):
            where = rng.choice(cells, cfg.n_objects, replace=False)
            self.cells[i, where] = rng.choice(present[i], cfg.n_objects)
        self.pos = rng.integers(cells, size=n)
        self.cells[np.arange(n), self.pos] = -1

    def step(self, cr, explore=0.02):
        cfg, rng, g = self.cfg, self.rng, self.cfg.grid
        n = cr.n
        rows = np.arange(n)
        r, c = np.divmod(self.pos, g)
        nb = np.stack([((r - 1) % g) * g + c, ((r + 1) % g) * g + c,
                       r * g + (c - 1) % g, r * g + (c + 1) % g], axis=1)
        seen = self.cells[rows[:, None], nb]
        q = cr.values()
        u = q[rows[:, None], np.maximum(seen, 0)]
        u = u + getattr(cr, "hunger_gain", cfg.hunger_gain) * (0.5 - cr.energy)[:, None]
        u = u - getattr(cr, "caution", 0.0) * np.ones((n, 1))  # felt sickness
        u = np.where(seen >= 0, u, 0.0)
        p = np.exp((u - u.max(axis=1, keepdims=True)) / cfg.tau)
        p /= p.sum(axis=1, keepdims=True)
        p = (1 - explore) * p + explore / 4
        d = np.minimum((p.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1), 3)
        self.pos = nb[rows, d]
        eaten = self.cells[rows, self.pos]
        who = np.flatnonzero(eaten >= 0)
        cr.energy = np.clip(cr.energy - 0.01, 0, 1)
        if cfg.turnover:  # food regrows, so careful eaters are not left among poison
            j = rng.integers(g * g, size=n)
            fresh = np.flatnonzero((self.cells[rows, j] >= 0) & (rng.random(n) < cfg.turnover))
            pick = rng.integers(self.present.shape[1], size=fresh.size)
            self.cells[fresh, j[fresh]] = self.present[fresh, pick]
        if who.size == 0:
            return
        t = eaten[who]
        outcome = self.valence[who, t] * np.where(rng.random(who.size) < cfg.noise, -1.0, 1.0)
        cr.energy[who] = np.clip(cr.energy[who] + 0.08 * outcome, 0, 1)
        cr.learn(who, t, outcome)
        self.cells[who, self.pos[who]] = -1
        for i in who:  # a new object appears on a free cell
            while True:
                j = rng.integers(g * g)
                if self.cells[i, j] < 0 and j != self.pos[i]:
                    break
            self.cells[i, j] = rng.choice(self.present[i])

    def run(self, cr, steps, explore=0.02):
        for _ in range(steps):
            self.step(cr, explore)
