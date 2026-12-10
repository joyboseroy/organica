"""Twins live apart, then share a common world. Swaps are done at the end of life.

python experiment.py                 full pilot (10 seeds)
python experiment.py --seeds 2 --quick
"""
import argparse
import copy
import csv
import os

import numpy as np

from organica import Config, Genome, Creatures, World, with_memory_from

PAIRS = 32
HALF = 12  # object types present in any one world


def make_worlds(cfg, condition, rng):
    n = 2 * PAIRS
    valence = rng.choice([-1.0, 1.0], (n, cfg.n_types))
    present = np.array([rng.choice(cfg.n_types, HALF, replace=False) for _ in range(n)])
    if condition == "same":  # identical rules for everyone, only luck differs
        valence[:] = valence[0]
        present[:] = present[0]
    return valence, present


def twin_gap(p, types=None):
    """Mean absolute difference in approach probability between twins."""
    d = np.abs(p[0::2] - p[1::2])
    return float(d.mean() if types is None else d[:, types].mean())


def wrong_beliefs(p, valence, types):
    p, v = p[:, types], valence[types]
    fear = float((p[:, v > 0] < 0.2).mean())   # avoids something that is food
    trust = float((p[:, v < 0] > 0.8).mean())  # takes something that is poison
    return fear, trust


def share(p_self, p_chimera, p_donor):
    """0: still behaves like itself. 1: behaves like the donor."""
    axis = p_donor - p_self
    return float(np.mean(np.sum((p_chimera - p_self) * axis, axis=1)
                         / np.maximum(np.sum(axis * axis, axis=1), 1e-12)))


def run_one(cfg, seed, condition, life, garden, garden_explore, checkpoints):
    genome = Genome(cfg, seed)
    rng = np.random.default_rng([seed, 2, condition == "same"])
    valence, present = make_worlds(cfg, condition, rng)
    cr = Creatures(cfg, genome, 2 * PAIRS)
    World(cfg, valence, present, rng).run(cr, life)

    swaps = {}
    if cfg.memory != "none":
        p = cr.approach()
        twin = np.arange(2 * PAIRS) ^ 1
        stranger = (np.arange(2 * PAIRS) + 2) % (2 * PAIRS)
        s_rng = np.random.default_rng([seed, 3])
        swaps = {
            "swap_twin": share(p, with_memory_from(cr, twin).approach(), p[twin]),
            "swap_stranger": share(p, with_memory_from(cr, stranger).approach(), p[twin]),
            "swap_scrambled": share(p, with_memory_from(cr, twin, s_rng).approach(), p[twin]),
        }

    # The common world is drawn once per seed, whatever the condition.
    g_rng = np.random.default_rng([seed, 4])
    g_valence = g_rng.choice([-1.0, 1.0], cfg.n_types)
    g_types = np.sort(g_rng.choice(cfg.n_types, HALF, replace=False))
    absent = np.setdiff1d(np.arange(cfg.n_types), g_types)
    n = 2 * PAIRS
    world = World(cfg, np.tile(g_valence, (n, 1)), np.tile(g_types, (n, 1)), g_rng)
    cr = copy.deepcopy(cr)
    rows, done = [], 0
    for t in checkpoints:
        world.run(cr, t - done, garden_explore)
        done = t
        p = cr.approach()
        fear, trust = wrong_beliefs(p, g_valence, g_types)
        rows.append(dict(garden_step=t, gap_all=twin_gap(p), gap_present=twin_gap(p, g_types),
                         gap_absent=twin_gap(p, absent), false_fear=fear, false_trust=trust, **swaps))
        if t >= garden:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/runs.csv")
    a = ap.parse_args()
    life, garden = (1000, 2000) if a.quick else (5000, 10000)
    checkpoints = [c for c in (0, 500, 2000, 5000, 10000) if c <= garden]

    # name, config, conditions, forced exploration levels in the common world
    both, normal = ("different", "same"), (0.02,)
    arms = [("none", Config(memory="none"), both, (0.02, 0.5)),
            ("episodic", Config(), both, (0.02, 0.5)),
            ("sdm", Config(memory="sdm", capacity=256), both, (0.02, 0.5))]
    for cap in (16, 256):
        arms.append((f"episodic_cap{cap}", Config(capacity=cap), ("different",), normal))
    for lam in (0.25, 0.75):
        arms.append((f"episodic_lam{lam}", Config(lam=lam), ("different",), normal))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fields = ["arm", "seed", "condition", "explore", "garden_step", "gap_all", "gap_present",
              "gap_absent", "false_fear", "false_trust", "swap_twin", "swap_stranger", "swap_scrambled"]
    key = lambda r: (r["arm"], str(r["seed"]), r["condition"], str(r["explore"]))
    done = set()
    if os.path.exists(a.out):  # resume
        with open(a.out) as f:
            done = {key(r) for r in csv.DictReader(f)}
    new = not done
    with open(a.out, "w" if new else "a", newline="") as f:
        w = csv.DictWriter(f, fields)
        if new:
            w.writeheader()
        for seed in range(a.seeds):
            for name, cfg, conditions, explores in arms:
                for cond in conditions:
                    for ex in explores:
                        ident = dict(arm=name, seed=seed, condition=cond, explore=ex)
                        if key(ident) in done:
                            continue
                        for row in run_one(cfg, seed, cond, life, garden, ex, checkpoints):
                            w.writerow({**ident, **row})
                        f.flush()
            print("seed", seed, "done", flush=True)


if __name__ == "__main__":
    main()
