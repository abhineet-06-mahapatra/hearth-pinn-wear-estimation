"""
reproduce.py - one command to check the headline results.

    python reproduce.py            rebuild the headline tables from the saved per-run results and check they match the committed
                                   tables (fast, no training, does not touch the test data), then run the test suite.
    python reproduce.py --no-tests only the table check.

It deliberately does NOT retrain anything. Retraining the final experiments is not allowed (the test furnaces were scored once; see
docs/), and the training scripts in simulator/ are resumable if you want to rerun the development runs yourself.
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
METRICS = ["skull", "iso", "wall", "bounds_violation", "regrowth"]


def check_final():
    runs = pd.read_csv(os.path.join(FIG, "final_runs.csv"))
    saved = pd.read_csv(os.path.join(FIG, "final_scores.csv"), header=[0, 1], index_col=[0, 1, 2])
    mine = runs.groupby(["split", "model", "k_failed"])[METRICS].mean()
    ok = True
    for key, row in saved.iterrows():
        for m in METRICS:
            a, b = mine.loc[key, m], row[(m, "mean")]
            if not np.isclose(a, b, atol=6e-5):
                print(f"  MISMATCH final {key} {m}: rebuilt {a:.4f} vs saved {b:.4f}")
                ok = False
    return ok, mine


def check_residual():
    runs = pd.read_csv(os.path.join(FIG, "residual_final_runs.csv"))
    saved = pd.read_csv(os.path.join(FIG, "residual_final_scores.csv"))
    mine = runs.groupby(["split", "frac", "method", "k_failed"])[METRICS].mean().reset_index()
    merged = saved.merge(mine, on=["split", "frac", "method", "k_failed"], suffixes=("_s", "_m"))
    ok = len(merged) == len(saved)
    for m in METRICS:
        bad = ~np.isclose(merged[m + "_s"], merged[m + "_m"], atol=6e-5)
        if bad.any():
            print(f"  MISMATCH residual {m}: {int(bad.sum())} rows")
            ok = False
    return ok, mine


def main():
    ok1, final = check_final()
    ok2, res = check_residual()
    print("Headline table 1 - final one-shot test, no sensors failed (R2 of change since day 0):")
    print(final.xs(0, level="k_failed")[["skull", "iso", "wall"]].round(3).to_string())
    print("\nHeadline table 2 - heat-conduction loss, 100% labels, no sensors failed:")
    t = res[(res.frac == 1.0) & (res.k_failed == 0)].set_index(["split", "method"])[["skull", "iso", "wall", "bounds_violation"]]
    print(t.round(3).to_string())
    print("\nrebuilt tables match the saved ones:", "YES" if ok1 and ok2 else "NO")
    if "--no-tests" in sys.argv:
        return 0 if ok1 and ok2 else 1
    code = subprocess.call([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q"])
    return 0 if ok1 and ok2 and code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
