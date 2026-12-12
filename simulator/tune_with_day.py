"""
tune_with_day.py
Re-tunes the physics-constrained GRU after the day input was added (the original window and size were chosen without it).
Validation furnaces only; test sets and the new furnaces are never loaded. Rule fixed in advance: best mean validation R2 over the
three targets (2 seeds); within 0.01 of the best, the simpler setting (smaller window x hidden) wins. All settings are scored on the
same validation days (day >= 119, which a 120-day window can reach).
  python simulator/tune_with_day.py       writes figures/tune_with_day.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import followup as fu  # noqa: E402
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402
import windows as wd  # noqa: E402

GRID = [(60, 32), (60, 64), (60, 128), (120, 32), (120, 64)]
SEEDS = (0, 1)


def main():
    frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "val")}
    rows = []
    for length, hidden in GRID:
        sets, _, y_std = wd.make_window_sets(frames, length=length, stride=sd.STRIDE)
        sets = fu.with_day(sets)
        va = sets["val"]
        keep = va["day"] >= 119
        for seed in SEEDS:
            model, _ = sd.fit_dropout(sets, y_std, seed, 1.0, 1.0, hidden=hidden)
            pred = tg.predict(model, va["X"].astype(np.float32)) * y_std
            r2 = tg.r2_per_target(va["y"][keep], pred[keep])
            rows.append(dict(window=length, hidden=hidden, seed=seed, skull=r2[0], iso=r2[1], wall=r2[2]))
            print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    os.makedirs("figures", exist_ok=True)
    t.round(4).to_csv("figures/tune_with_day.csv", index=False)
    m = t.groupby(["window", "hidden"])[["skull", "iso", "wall"]].mean()
    m["mean_r2"] = m.mean(axis=1)
    print(m.round(3).to_string())


if __name__ == "__main__":
    main()
