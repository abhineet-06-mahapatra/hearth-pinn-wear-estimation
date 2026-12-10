"""
final_evaluation.py  (Week 8)
Three things in one script, all on the same windows and the same targets (change since day 0 of skull, 1150 C distance and wall):

 1. The classical method (straight-line extrapolation, baselines.ClassicalBaseline) next to the data-only and the physics-informed
    network, with 0, 1, 2 and 3 thermocouples failed.
 2. A per-sensor breakdown: how much does the score drop when each particular sensor, or pair of sensors, is lost?
    This tests the idea that the three sensors are largely redundant.
 3. The out-of-distribution test (test_ood.csv: carbon conductivity above the range seen in training).

How the classical method is scored on a change: it gives an ABSOLUTE estimate from one day's readings, so its estimate of the change
is (estimate from today's readings) minus (estimate from the furnace's reference readings, the median of its first 10 days). It uses no
labels. If TC1 or TC3 is unavailable, it cannot extrapolate, and it predicts 'no change' (zero). Its skull estimate is a constant, so its
skull change is zero too. The networks are trained exactly as in sensor_dropout.py (random sensor masking, window 60, hidden 64).

TEST SETS ARE LOOKED AT ONCE.
  python simulator/final_evaluation.py             development run: train + validation only. Writes figures/week8_val_*.csv
  python simulator/final_evaluation.py --final     adds test.csv and test_ood.csv. Writes figures/final_*.csv and REFUSES to run a
                                                   second time (use --again only if you accept that the test sets are no longer untouched).
Run --final only when the models, settings and experiment are frozen. Never change anything after seeing those numbers.
Options: --seeds 3 --epochs 40 --quick (quick never writes files)
"""
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import baselines as bl  # noqa: E402
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402
import train_pinn as tp  # noqa: E402
import windows as wd  # noqa: E402

FINAL_PREFIX = os.path.join("figures", "final")
DEV_PREFIX = os.path.join("figures", "week8_val")
METRICS = ["skull", "iso", "wall", "bounds_violation", "regrowth"]
CONFIGS = [(0.0, 0.0), (1.0, 1.0)]
MODEL_NAMES = {(0.0, 0.0): "data-only network", (1.0, 1.0): "physics-informed network"}


def check_final_allowed(path, again=False):
    """The test sets are looked at once: stop if a final result already exists, unless --again was given."""
    if os.path.exists(path) and not again:
        raise SystemExit(f"{path} already exists, so the test sets have been looked at. Not running again. "
                         "Use --again only if you accept that the test sets are then no longer untouched.")


def combo_name(combo):
    return "none" if len(combo) == 0 else "+".join(wd.TC[j] for j in combo)


def classical_change_predictions(clf, df, win, mask):
    """Classical estimate of the change since day 0, in metres, for each window. Returns (N, 3) as [skull, iso, wall].
    df: the raw DataFrame of the split. win: its windows (needs 'scenario' and 'day' = the window's last day).
    mask: bool (N, 3), True = that sensor is out. Without TC1 and TC3 (today, or in the reference) the method predicts zero change."""
    df = bl.clean(df)
    piv = {c: df.pivot(index="scenario", columns="day", values=c) for c in wd.TC}
    first = piv[wd.TC[0]]
    s_pos = first.index.get_indexer(win["scenario"])
    d_pos = first.columns.get_indexer(win["day"])
    grid = {c: piv[c].to_numpy(float) for c in wd.TC}
    now = np.stack([grid[c][s_pos, d_pos] for c in wd.TC], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)                  # all-NaN reference period: median is NaN, handled below
        ref_all = np.stack([np.nanmedian(grid[c][:, :wd.REF_DAYS], axis=1) for c in wd.TC], axis=1)
    ref = ref_all[s_pos]
    now = np.where(mask, np.nan, now)
    est_now = clf.predict(pd.DataFrame(now, columns=wd.TC))
    est_ref = clf.predict(pd.DataFrame(ref, columns=wd.TC))
    iso = est_now["iso1150_m"].to_numpy() - est_ref["iso1150_m"].to_numpy()
    wall = est_now["remaining_m"].to_numpy() - est_ref["remaining_m"].to_numpy()
    out = np.zeros((len(now), 3))
    out[:, 1] = np.where(np.isfinite(iso), iso, 0.0)
    out[:, 2] = np.where(np.isfinite(wall), wall, 0.0)
    return out                                                              # skull change is 0: the classical skull estimate is a constant


def evaluate_classical(clf, df, win):
    """Same rows as sensor_dropout.evaluate_combos, for the classical method."""
    nxt = wd.pair_index(win["scenario"], win["day"], sd.STRIDE)
    rows = []
    for k in range(sd.N_SENSORS + 1):
        for combo in itertools.combinations(range(sd.N_SENSORS), k):
            mask = np.zeros((len(win["y"]), sd.N_SENSORS), dtype=bool)
            mask[:, list(combo)] = True
            pred = classical_change_predictions(clf, df, win, mask)
            r2 = tg.r2_per_target(win["y"], pred)
            b, g = tp.violation_rates(win["y0"] + pred, pred[:, 2], nxt)
            rows.append(dict(combo=combo, k_failed=k, skull=r2[0], iso=r2[1], wall=r2[2], bounds_violation=b, regrowth=g))
    return rows


def tag(rows, **fixed):
    return [dict(fixed, combo_name=combo_name(r["combo"]), **{k: v for k, v in r.items() if k != "combo"}) for r in rows]


def summarise(runs):
    """Mean over the combinations of failed sensors within a seed, then mean and std over seeds."""
    per_seed = runs.groupby(["split", "model", "seed", "k_failed"])[METRICS].mean().reset_index()
    return per_seed.groupby(["split", "model", "k_failed"])[METRICS].agg(["mean", "std"])


def per_sensor(runs):
    """Mean over seeds of each particular combination of failed sensors (k = 1 and 2)."""
    sub = runs[runs.k_failed.isin([1, 2])]
    return sub.groupby(["split", "model", "k_failed", "combo_name"])[["skull", "iso", "wall"]].mean()


def main(argv):
    arg = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    quick, final, again = "--quick" in argv, "--final" in argv, "--again" in argv
    n_seeds = arg("--seeds", 1 if quick else 3)
    epochs = arg("--epochs", 3 if quick else 40)
    hidden = 16 if quick else sd.HIDDEN
    prefix = FINAL_PREFIX if final else DEV_PREFIX
    if final and not quick:
        check_final_allowed(prefix + "_scores.csv", again)
    names = ["train", "val"] + (["test", "test_ood"] if final else [])
    frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in names}
    if quick:
        keep = sorted(frames["train"].scenario.unique())[:40]
        frames["train"] = frames["train"][frames["train"].scenario.isin(keep)]
    sets, scaler, y_std = wd.make_window_sets(frames, length=sd.LENGTH, stride=sd.STRIDE)
    scored = [n for n in names if n != "train"]
    clean_train = bl.clean(frames["train"])
    clf = bl.ClassicalBaseline().fit(clean_train[bl.usable(clean_train)])
    rows = []
    for split in scored:
        rows += tag(evaluate_classical(clf, frames[split], sets[split]), split=split, model="classical", seed=0)
    for lam_b, lam_m in CONFIGS:
        for seed in range(n_seeds):
            t = time.time()
            model, _ = sd.fit_dropout(sets, y_std, seed, lam_b, lam_m, hidden=hidden, epochs=epochs)
            for split in scored:
                rows += tag(sd.evaluate_combos(model, sets[split], y_std), split=split, model=MODEL_NAMES[(lam_b, lam_m)], seed=seed)
            print(f"  trained and scored {MODEL_NAMES[(lam_b, lam_m)]}, seed {seed} ({time.time() - t:.0f} s)", flush=True)
    runs = pd.DataFrame(rows)
    table = summarise(runs)
    pd.set_option("display.width", 220)
    for split in scored:
        print(f"\n=== {split}: mean (std over seeds) by number of failed thermocouples ===")
        print(table.loc[split].round(3).to_string())
    print("\n=== Which sensors are lost (k = 1 and 2), mean over seeds ===")
    print(per_sensor(runs).round(3).to_string())
    if quick:
        return
    os.makedirs("figures", exist_ok=True)
    runs.round(5).to_csv(prefix + "_runs.csv", index=False)
    table.round(4).to_csv(prefix + "_scores.csv")
    per_sensor(runs).round(4).to_csv(prefix + "_per_sensor.csv")
    print(f"\nSaved {prefix}_runs.csv, {prefix}_scores.csv, {prefix}_per_sensor.csv")
    print("FINAL: test sets were used. Do not change anything and run this again." if final else "Test sets were not used.")


if __name__ == "__main__":
    main(sys.argv[1:])
