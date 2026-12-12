"""
followup_tuned.py
Second look on the new furnaces (fresh, fresh_ood) with the GRU setting chosen by tune_with_day.py (window 120, hidden 64, plus day).
These furnaces were already scored once in followup.py, so this is NOT an untouched test: the setting was chosen on validation only,
but the furnaces are no longer unseen. Scored on days >= 119 (what a 120-day window can reach); boosted trees (+day) from followup.py
are scored on the same days. Writes figures/followup_tuned_scores.csv.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import followup as fu  # noqa: E402

import __main__  # noqa: E402
__main__.WindowModel = fu.WindowModel   # the saved models were pickled while followup.py ran as a script
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402
import windows as wd  # noqa: E402

LENGTH, HIDDEN = 120, 64


def main():
    tr = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "val")}
    sets, scaler, y_std = wd.make_window_sets(tr, length=LENGTH, stride=sd.STRIDE)
    sets = fu.with_day(sets)
    models = [sd.fit_dropout(sets, y_std, s, 1.0, 1.0, hidden=HIDDEN)[0] for s in fu.SEEDS]
    saved = pickle.load(open(fu.MODEL_FILE, "rb"))
    fresh = fu.make_fresh()
    rows = []
    for split, frame in fresh.items():
        w120 = fu.window_sets({split: frame}, scaler)[split]
        w120["X"] = fu.add_day(w120["X"], w120["day"])
        w60 = fu.window_sets({split: frame}, saved["scaler"])[split]
        keep60 = w60["day"] >= 119
        for seed, m in zip(fu.SEEDS, models):
            p = tg.predict(m, w120["X"].astype(np.float32)) * y_std
            r = tg.r2_per_target(w120["y"], p)
            rows.append(dict(split=split, model="GRU physics +day, window 120", seed=seed, skull=r[0], iso=r[1], wall=r[2]))
        for name in ("trees +day", "GRU physics +day"):
            for seed in fu.SEEDS:
                p = fu.predict_change(name, saved["models"][(name, seed)], w60, (), saved["y_std"])
                r = tg.r2_per_target(w60["y"][keep60], p[keep60])
                rows.append(dict(split=split, model=name + (", window 60" if "GRU" in name else ""), seed=seed, skull=r[0], iso=r[1], wall=r[2]))
    t = pd.DataFrame(rows).groupby(["split", "model"])[["skull", "iso", "wall"]].mean()
    t.round(4).to_csv("figures/followup_tuned_scores.csv")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
