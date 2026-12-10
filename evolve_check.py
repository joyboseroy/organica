"""Take childhood away from the evolved creatures, keeping every other gene.

If the creatures do as well without it, the evolved childhood was not what
made them good. Run after evolve.py.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from evolve import GENES, evaluate

if __name__ == "__main__":
    pops = np.load("results/final_genomes.npy")
    jobs = []
    for p, genomes in enumerate(pops):
        born_adult = genomes.copy()
        born_adult[:, list(GENES).index("childhood")] = 0.0
        for seed in range(9000, 9004):
            jobs.append((f"{p} with childhood", genomes, seed))
            jobs.append((f"{p} childhood removed", born_adult, seed))
    with Pool() as pool:
        d = pd.DataFrame(pool.map(evaluate, jobs))
    table = d.groupby("genes")[["nutrition", "seen", "unseen"]].mean().round(3)
    table.to_csv("results/evolution_ablation.csv")
    print(table)
