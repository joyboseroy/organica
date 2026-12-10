"""Organica v0.3, after Steve Grand's Creatures: chemistry, genes, life stages, breeding.

Each creature has
  chemistry   energy (hunger is its lack) and a toxin that builds up after
              poison and fades. Hunger makes it bolder, sickness warier.
              Learning is driven by the reward or punishment of each meal.
  genes       how long childhood lasts, how much brain it is born with, how
              plastic and curious it is when young, its adult learning rate,
              how strongly hunger and sickness act, how fast toxin clears
  life stages genes take effect by age: baby, child, adolescent, adult
Parents are chosen by nutrition over their whole life. Children get crossed and
mutated genes. Nothing learned is inherited. Every generation gets a new rule,
so what can be selected is the way of learning, not the answers.

The question: left to selection, do creatures end up with a childhood?

python evolve.py                  4 independent populations, 40 generations
python evolve.py --story          print one creature's life
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from childhood import Brains, make_rule, N, K, HIDDEN
from organica import Config, World

LIFE = 24000
# World.step drains 0.01 energy a step, which would leave these slow learners
# permanently starved. Resting metabolism gives most of it back (net drain 0.001).
RESTORE = 0.009
TURNOVER = 0.4  # food regrowth (see Config.turnover)

# name: (low, high)
GENES = {
    "childhood": (0.0, 0.8),      # share of life spent maturing
    "birth_brain": (2, HIDDEN),   # hidden units working at birth
    "plasticity": (1.0, 4.0),     # learning-rate multiplier at birth
    "curiosity": (0.02, 0.6),     # random moves at birth
    "learn_rate": (0.01, 0.1),    # adult learning rate
    "hunger_gain": (0.0, 0.6),
    "pain_gain": (0.0, 0.6),
    "toxin_life": (10, 200),      # steps for toxin to halve
}
LOW = np.array([v[0] for v in GENES.values()], float)
HIGH = np.array([v[1] for v in GENES.values()], float)


def express(genomes):
    """Genomes are stored in [0, 1]; return named trait arrays."""
    v = LOW + genomes * (HIGH - LOW)
    return {name: v[:, i] for i, name in enumerate(GENES)}


class Creature(Brains):
    def __init__(self, rng, genomes):
        super().__init__(rng)
        self.t = express(genomes)
        self.toxin = np.zeros(N)
        self.caution = np.zeros((N, 1))
        self.hunger_gain = self.t["hunger_gain"][:, None]
        self.reward = np.zeros(N)
        self.punishment = np.zeros(N)
        self.mask = np.ones((N, HIDDEN))
        self.lr = self.t["learn_rate"].copy()

    def values(self):
        if self._cache is None:
            h = np.tanh(np.matmul(self.x[None], self.w1) + self.b1[:, None, :]) * self.mask[:, None, :]
            self._cache = np.matmul(h, self.w2[:, :, None])[:, :, 0] + self.b2[:, None]
        return self._cache

    def learn(self, who, types, r):
        self.reward[who] += r > 0
        self.punishment[who] += r < 0
        self.toxin[who] = np.minimum(self.toxin[who] + 0.1 * (r < 0), 1.0)
        x, mask, lr = self.x[types], self.mask[who], self.lr[who][:, None]
        h = np.tanh(np.einsum("ni,nih->nh", x, self.w1[who]) + self.b1[who]) * mask
        err = np.clip(r - np.sum(h * self.w2[who], axis=1) - self.b2[who], -2, 2)[:, None]
        back = err * self.w2[who] * (1 - h ** 2) * mask
        self.w2[who] += lr * err * h
        self.b2[who] += lr[:, 0] * err[:, 0]
        self.w1[who] += lr[:, :, None] * x[:, :, None] * back[:, None, :]
        self.b1[who] += lr * back
        self._cache = None

    def mature(self, step):
        """Apply the genes that depend on age. Returns random-move rates."""
        t = self.t
        span = np.maximum(t["childhood"] * LIFE, 1)
        age = np.minimum(step / span, 1.0)
        on = np.floor(t["birth_brain"] + age * (HIDDEN - t["birth_brain"]) + 1e-9)
        self.mask = (np.arange(HIDDEN)[None] < on[:, None]).astype(float)
        self.lr = t["learn_rate"] * (t["plasticity"] - (t["plasticity"] - 1) * age)
        self._cache = None
        return 0.02 + (t["curiosity"] - 0.02) * (1 - age)

    def digest(self):
        self.energy = np.minimum(self.energy + RESTORE, 1.0)
        self.toxin *= 0.5 ** (1 / self.t["toxin_life"])
        self.caution = (self.t["pain_gain"] * self.toxin)[:, None]


class VaryingWorld(World):
    """World.step with a separate random-move rate for each creature."""

    def step(self, cr, explore):
        super().step(cr, np.asarray(explore)[:, None])


def live(genomes, seed, record=None):
    rng = np.random.default_rng([seed, 20])
    value, _, _, train, test = make_rule(rng)
    cr = Creature(rng, genomes)
    world = VaryingWorld(Config(turnover=TURNOVER), np.tile(value, (N, 1)), np.tile(train, (N, 1)), rng)
    explore = cr.mature(0)
    for step in range(LIFE):
        if step % 100 == 0:
            explore = cr.mature(step)
        cr.digest()
        world.step(cr, explore)
        if record is not None:
            record(step, cr, value)
    right = np.sign(cr.values()) == value
    return cr.reward - cr.punishment, right[:, train].mean(axis=1), right[:, test].mean(axis=1)


def breed(genomes, fitness, rng):
    """Two parents per child, each the better of three; crossover and mutation."""
    def pick():
        c = rng.integers(N, size=(N, 3))
        return c[np.arange(N), np.argmax(fitness[c], axis=1)]
    a, b = genomes[pick()], genomes[pick()]
    child = np.where(rng.random(a.shape) < 0.5, a, b)
    child = child + rng.normal(0, 0.08, a.shape) * (rng.random(a.shape) < 0.25)
    return np.clip(child, 0, 1)


def evolve(job):
    pop, generations = job
    rng = np.random.default_rng([pop, 30])
    genomes = rng.random((N, len(GENES)))
    rows = []
    for g in range(generations):
        fitness, seen, unseen = live(genomes, 1000 * pop + g)
        rows.append(dict(population=pop, generation=g, nutrition=fitness.mean(),
                         seen=seen.mean(), unseen=unseen.mean(),
                         **{k: v.mean() for k, v in express(genomes).items()}))
        genomes = breed(genomes, fitness, rng)
        if g % 10 == 9:
            print(f"population {pop} generation {g + 1}", flush=True)
    return rows, genomes


def evaluate(job):
    name, genomes, seed = job
    nutrition, seen, unseen = live(genomes, seed)
    return dict(genes=name, nutrition=nutrition.mean(), seen=seen.mean(), unseen=unseen.mean())


def story(seed=0):
    """Print the life of one creature with mid-range genes."""
    genomes = np.full((N, len(GENES)), 0.5)
    t = express(genomes)
    span = t["childhood"][0] * LIFE
    seen_reward = [0, 0]

    def record(step, cr, value):
        if (step + 1) % 2000:
            return
        frac = step / span
        stage = "baby" if frac < 0.2 else "child" if frac < 0.6 else "adolescent" if frac < 1 else "adult"
        good, bad = cr.reward[0] - seen_reward[0], cr.punishment[0] - seen_reward[1]
        seen_reward[:] = cr.reward[0], cr.punishment[0]
        right = (np.sign(cr.values()[0]) == value).mean()
        print(f"{step + 1:6d}  {stage:10s} brain {int(cr.mask[0].sum()):2d}  hunger {1 - cr.energy[0]:.2f}  "
              f"toxin {cr.toxin[0]:.2f}  ate good {int(good):3d} bad {int(bad):3d}  understands {right:.0%}")

    live(genomes, seed, record)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--populations", type=int, default=4)
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--story", action="store_true")
    a = ap.parse_args()
    if a.story:
        return story()
    with Pool() as pool:
        out = pool.map(evolve, [(p, a.generations) for p in range(a.populations)])
    d = pd.DataFrame([r for rows, _ in out for r in rows])
    d.to_csv("results/evolution.csv", index=False)
    np.save("results/final_genomes.npy", np.stack([g for _, g in out]))

    # evolved genes against unselected random genes, on rules neither has met
    groups = {f"evolved {p}": g for p, (_, g) in enumerate(out)}
    groups["random genes"] = np.random.default_rng(99).random((N, len(GENES)))
    jobs = [(name, g, seed) for name, g in groups.items() for seed in range(9000, 9004)]
    with Pool() as pool:
        scores = pd.DataFrame(pool.map(evaluate, jobs))
    table = scores.groupby("genes", sort=False)[["nutrition", "seen", "unseen"]].mean().round(3)
    table.to_csv("results/evolution_test.csv")
    print(table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["childhood", "birth_brain", "plasticity", "curiosity", "learn_rate", "toxin_life",
             "hunger_gain", "pain_gain", "nutrition", "unseen"]
    fig, axes = plt.subplots(2, 5, figsize=(13, 5), sharex=True)
    for ax, name in zip(axes.flat, names):
        for p, g in d.groupby("population"):
            ax.plot(g.generation, g[name], lw=0.9)
        ax.set_title(name, fontsize=9)
        if name in GENES:
            ax.set_ylim(*GENES[name])
    for ax in axes[1]:
        ax.set_xlabel("generation", fontsize=8)
    fig.tight_layout()
    fig.savefig("results/evolution.png", dpi=150)
    print(d.groupby(["population"]).tail(10).groupby("population")[names].mean().round(3).T)


if __name__ == "__main__":
    main()
