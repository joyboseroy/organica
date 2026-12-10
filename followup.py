"""Exploratory checks, added after seeing the pilot (so not predictions).

unlimited: an episode buffer large enough never to forget.
cautious:  lower temperature, no hunger effect, no forced exploration.
"""
import pandas as pd

from experiment import run_one
from organica import Config

arms = {
    "episodic": (Config(), 0.02),
    "unlimited": (Config(capacity=20000), 0.02),
    "cautious_habit": (Config(memory="none", tau=0.1, hunger_gain=0.0), 0.0),
    "cautious_episodic": (Config(tau=0.1, hunger_gain=0.0), 0.0),
}
rows = []
for seed in range(20):
    for name, (cfg, explore) in arms.items():
        for r in run_one(cfg, seed, "different", 5000, 10000, explore, [0, 500, 2000, 5000, 10000]):
            rows.append(dict(arm=name, seed=seed, **r))
d = pd.DataFrame(rows)
d.to_csv("results/followup_runs.csv", index=False)
cols = ["gap_present", "gap_absent", "false_fear", "false_trust"]
s = d.groupby(["arm", "garden_step"])[cols].mean().round(3)
s.to_csv("results/followup_summary.csv")
print(s.to_string())
