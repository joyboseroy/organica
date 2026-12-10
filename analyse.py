"""Summarise results/runs.csv: mean and 95% interval across seeds, plus one figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

d = pd.read_csv("results/runs.csv")
keys = ["arm", "condition", "explore", "garden_step"]
cols = ["gap_all", "gap_present", "gap_absent", "false_fear", "false_trust",
        "swap_twin", "swap_stranger", "swap_scrambled"]


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


g = d.groupby(keys)[cols]
summary = g.mean().round(3).join(g.agg(ci).round(3), rsuffix="_ci").reset_index()
summary.to_csv("results/summary.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
colors = {"none": "#555555", "episodic": "#1f6fb4", "sdm": "#c2571a"}
titles = ["Types present in the common world", "Same, with forced exploration",
          "Types absent from the common world"]
for ax, col, ex, title in zip(axes, ["gap_present", "gap_present", "gap_absent"],
                              [0.02, 0.5, 0.02], titles):
    for arm, color in colors.items():
        for cond, style in (("different", "-"), ("same", "--")):
            s = d[(d.arm == arm) & (d.condition == cond) & (d.explore == ex)].groupby("garden_step")[col]
            m = s.mean()
            ax.errorbar(range(len(m)), m, yerr=s.agg(ci), color=color, ls=style, capsize=2,
                        label=f"{arm}, {cond} lives")
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(len(m)), m.index)
    ax.set_xlabel("steps in common world")
axes[0].set_ylabel("difference between twins")
axes[0].set_ylim(0)
axes[2].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("results/figure.png", dpi=150)
