"""Organica v0.2: does growing up change what a creature can learn?

Objects have a colour and a shape (8 x 8). Colours and shapes each fall into two
hidden classes, and an object is food when the classes agree, poison otherwise
(an XOR-like rule that no single attribute reveals). 16 combinations are never
met during life and are used to test whether the rule was understood.

The brain is a small two-layer network. Childhood is made of
  brain      hidden units come online gradually (2 to 16)
  plasticity learning rate starts 3x high and settles to the adult value
  explore    many random moves at first, tapering to the adult 2%
  caregiver  chooses what is around: first shapes of one class (only colour
             matters), then adds colours of one class (only shape matters),
             then everything
All arms get the same lifetime. Controls are creatures born as adults.

python childhood.py            20 seeds, writes results/childhood_*.csv and a figure
python childhood.py --turnover 0.4    the same with food regrowing
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from organica import Config, World

N = 64                     # 32 twin pairs
K = 8                      # colours, and shapes
HIDDEN = 16
LIFE, CHILDHOOD = 24000, 8000
LR = 0.05                  # adult learning rate, tuned on adults only
CHECKS = [2000, 4000, 8000, 12000, 16000, 24000]

ARMS = {
    "born adult": (),
    "growing brain": ("brain",),
    "early plasticity": ("plasticity",),
    "early exploration": ("explore",),
    "maturing child": ("brain", "plasticity", "explore"),
    "adult with caregiver": ("caregiver",),
    "curious with caregiver": ("explore", "caregiver"),
    "child with caregiver": ("brain", "plasticity", "explore", "caregiver"),
}


class Brains:
    """N creatures with identical newborn networks. Fits organica.World."""

    def __init__(self, rng):
        self.n = N
        colour, shape = np.divmod(np.arange(K * K), K)
        self.x = np.concatenate([np.eye(K)[colour], np.eye(K)[shape]], axis=1)
        w1 = rng.normal(0, 0.5, (2 * K, HIDDEN))
        b1 = rng.normal(0, 0.5, HIDDEN)
        w2 = rng.normal(0, 0.1, HIDDEN)
        self.w1 = np.tile(w1, (N, 1, 1))
        self.b1 = np.tile(b1, (N, 1))
        self.w2 = np.tile(w2, (N, 1))
        self.b2 = np.zeros(N)
        self.energy = np.full(N, 0.5)
        self.mask = np.ones(HIDDEN)
        self.lr = LR
        self._cache = None

    def values(self):
        if self._cache is None:
            h = np.tanh(np.matmul(self.x[None], self.w1) + self.b1[:, None, :]) * self.mask
            self._cache = np.matmul(h, self.w2[:, :, None])[:, :, 0] + self.b2[:, None]
        return self._cache

    def learn(self, who, types, r):
        x = self.x[types]
        h = np.tanh(np.einsum("ni,nih->nh", x, self.w1[who]) + self.b1[who]) * self.mask
        out = np.sum(h * self.w2[who], axis=1) + self.b2[who]
        err = np.clip(r - out, -2, 2)
        back = err[:, None] * self.w2[who] * (1 - h ** 2) * self.mask
        self.w2[who] += self.lr * err[:, None] * h
        self.b2[who] += self.lr * err
        self.w1[who] += self.lr * x[:, :, None] * back[:, None, :]
        self.b1[who] += self.lr * back
        self._cache = None


def make_rule(rng):
    cc = rng.permutation([1] * (K // 2) + [-1] * (K // 2))
    sc = rng.permutation([1] * (K // 2) + [-1] * (K // 2))
    colour, shape = np.divmod(np.arange(K * K), K)
    value = (cc[colour] * sc[shape]).astype(float)
    # two held-out shapes per colour and two held-out colours per shape
    p, q = rng.permutation(K), rng.permutation(K)
    held = np.isin((q[shape] - p[colour]) % K, [0, 3])
    return value, cc[colour], sc[shape], np.flatnonzero(~held), np.flatnonzero(held)


def run(job):
    arm, seed, lr, turnover = job
    parts = ARMS[arm]
    rng = np.random.default_rng([seed, 10])
    value, colour_class, shape_class, train, test = make_rule(rng)
    brains = Brains(rng)
    cfg = Config(turnover=turnover)
    stage1 = train[shape_class[train] == 1]
    stage2 = train[(shape_class[train] == 1) | (colour_class[train] == 1)]
    tile = lambda s: np.tile(s, (N, 1))
    first = stage1 if "caregiver" in parts else train
    world = World(cfg, np.tile(value, (N, 1)), tile(first), np.random.default_rng([seed, 11]))
    rows = []
    for t in range(LIFE):
        age = min(t / CHILDHOOD, 1.0)
        if t % 100 == 0:
            if "caregiver" in parts:
                world.present = tile(stage1 if age < 0.375 else stage2 if age < 0.75 else train)
            if "brain" in parts:
                on = 2 + int(age * (HIDDEN - 2))
                brains.mask = (np.arange(HIDDEN) < on).astype(float)
                brains._cache = None
            brains.lr = lr * (3 - 2 * age) if "plasticity" in parts else lr
        explore = 0.02 + 0.48 * (1 - age) if "explore" in parts else 0.02
        world.step(brains, explore)
        if t + 1 in CHECKS:
            right = np.sign(brains.values()) == value
            p = 1 / (1 + np.exp(-brains.values() / cfg.tau))
            rows.append(dict(arm=arm, seed=seed, step=t + 1, lr=lr,
                             seen=right[:, train].mean(), unseen=right[:, test].mean(),
                             twin_gap=np.abs(p[0::2] - p[1::2]).mean()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--turnover", type=float, default=0.0, help="food regrowth; writes *_regrow files")
    a = ap.parse_args()
    jobs = [(arm, seed, LR, a.turnover) for seed in range(a.seeds) for arm in ARMS]
    with Pool() as pool:
        d = pd.DataFrame([r for rows in pool.map(run, jobs) for r in rows])
    tag = "_regrow" if a.turnover else ""
    d.to_csv(f"results/childhood_runs{tag}.csv", index=False)
    report(d, tag)


def report(d, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    end = d[d.step == LIFE]
    base = end[end.arm == "born adult"].set_index("seed")
    out = []
    for arm in ARMS:
        e = end[end.arm == arm].set_index("seed")
        row = dict(arm=arm, seen=e.seen.mean(), unseen=e.unseen.mean(), twin_gap=e.twin_gap.mean())
        for col in ("seen", "unseen"):  # paired difference from adults, 95% interval
            z = e[col] - base[col]
            row[col + "_vs_adult"] = z.mean()
            row[col + "_ci"] = stats.t.ppf(0.975, len(z) - 1) * z.std() / np.sqrt(len(z)) if len(z) > 1 else np.nan
        out.append(row)
    s = pd.DataFrame(out).round(3)
    s.to_csv(f"results/childhood_summary{tag}.csv", index=False)
    print(s.to_string(index=False))

    shown = {"born adult": "#555555", "maturing child": "#1f6fb4",
             "adult with caregiver": "#c2571a", "child with caregiver": "#2e8b57"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, col, title in zip(axes, ["seen", "unseen"], ["Objects met in life", "Objects never met"]):
        for arm, c in shown.items():
            g = d[d.arm == arm].groupby("step")[col].mean()
            ax.plot(g.index, g, color=c, marker="o", ms=3, label=arm)
        ax.axvline(CHILDHOOD, color="#aaaaaa", lw=0.8, ls=":")
        ax.axhline(0.5, color="#aaaaaa", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("age in steps (childhood ends at the dotted line)", fontsize=8)
    axes[0].set_ylabel("share judged correctly")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"results/childhood{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
