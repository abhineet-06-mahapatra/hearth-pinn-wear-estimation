"""
followup.py
Follow-up checks, added after the frozen final evaluation (final_evaluation.py) had already used test.csv and test_ood.csv:

 1. Are ridge regression and boosted trees on a summary of the same 60-day window as good as the GRU?
 2. How much does it help to give every model the number of days since day 0?
 3. Can the physical rules be applied to the OUTPUT (clipping, running minimum) instead of the loss?

Because the old test sets had already been seen, this script makes NEW furnaces (seeds 3000+ and 4000+) that no model or
choice has been scored on. All models train on train.csv with the same random sensor masking; the networks use val.csv for
early stopping.

  python simulator/followup.py            train and score validation furnaces; saves the models
  python simulator/followup.py --final    score the saved models once on the new furnaces and on the old test sets
                                          (refuses to run a second time)

--final reuses the saved models, so nothing is retrained after the validation run.
Writes figures/followup_val_*.csv and figures/followup_final_*.csv.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

sys.path.insert(0, os.path.dirname(__file__))
import baselines as bl  # noqa: E402
import final_evaluation as fe  # noqa: E402
import hearth_simulator_v2 as sim  # noqa: E402
import make_dataset as md  # noqa: E402
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402
import train_pinn as tp  # noqa: E402
import windows as wd  # noqa: E402

FRESH_SEEDS = {"fresh": range(3000, 3030), "fresh_ood": range(4000, 4020)}
SPLITS_FINAL = ["fresh", "fresh_ood", "test", "test_ood"]
SEEDS = (0, 1, 2)
DAY_SCALE = 730.0
MODEL_FILE = os.path.join("data", "followup_models.pkl")
METRICS = ["skull", "iso", "wall", "bounds_violation", "regrowth"]


# ------------------------------------------------------------------ inputs
def add_day(X, day):
    """Append the days since day 0 (divided by 730) as a tenth channel. Sensor masking leaves it alone."""
    col = np.broadcast_to((np.asarray(day, float) / DAY_SCALE)[:, None, None], (len(X), X.shape[1], 1))
    return np.concatenate([X, col], axis=2)


def summary_features(X):
    """Per window: mean over 60 days, mean over the last 10, spread and last day of the six reading channels, the share of
    missing days per sensor, and the day number if the windows carry it. X is scaled, so a missing reading is 0."""
    r = X[:, :, :6]
    parts = [r.mean(axis=1), r[:, -10:].mean(axis=1), r.std(axis=1), r[:, -1], X[:, :, 6:9].mean(axis=1)]
    if X.shape[2] > 9:
        parts.append(X[:, -1, 9:])
    return np.concatenate(parts, axis=1)


# ------------------------------------------------------------------ rules applied to outputs
def clip_outputs(pred_abs):
    """Force absolute predictions [skull, isotherm, wall] to be possible: no negatives, isotherm within wall + skull."""
    skull = np.maximum(pred_abs[:, 0], 0.0)
    wall = np.maximum(pred_abs[:, 2], 0.0)
    iso = np.clip(pred_abs[:, 1], 0.0, wall + skull)
    return np.column_stack([skull, iso, wall])


def running_min_wall(pred, scenario, day):
    """The wall cannot grow back: replace each predicted wall change by the smallest so far for that furnace.
    Uses only past windows, so it could be applied as readings arrive."""
    out = pred.copy()
    for s in np.unique(scenario):
        idx = np.flatnonzero(scenario == s)
        idx = idx[np.argsort(day[idx])]
        out[idx, 2] = np.minimum.accumulate(pred[idx, 2])
    return out


def post_process(pred, win, how):
    """pred: predicted CHANGE (n, 3) in metres. how: 'none', 'clip' or 'clip+runmin'. Returns the processed change."""
    if how == "none":
        return pred
    if how == "clip+runmin":
        pred = running_min_wall(pred, win["scenario"], win["day"])
    return clip_outputs(win["y0"] + pred) - win["y0"]


def score(pred, win):
    nxt = wd.pair_index(win["scenario"], win["day"], sd.STRIDE)
    r2 = tg.r2_per_target(win["y"], pred)
    bounds, regrowth = tp.violation_rates(win["y0"] + pred, pred[:, 2], nxt)
    return dict(zip(METRICS, [*r2, bounds, regrowth]))


# ------------------------------------------------------------------ models
class WindowModel:
    """Ridge or boosted trees on summary_features, trained with the same share of masked windows as the networks."""
    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        mask = sd.random_training_mask(len(X), rng)
        F = summary_features(sd.mask_sensors(torch.as_tensor(X), torch.as_tensor(mask)).numpy())
        if self.kind == "ridge":
            make = lambda: RidgeCV(alphas=np.logspace(-2, 4, 13))
        else:
            make = lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=100,
                                                         early_stopping=False, random_state=self.seed)
        self.models = [make().fit(F, y[:, j]) for j in range(3)]
        return self

    def predict(self, X):
        F = summary_features(X)
        return np.column_stack([m.predict(F) for m in self.models])


def with_day(sets):
    return {n: dict(w, X=add_day(w["X"], w["day"])) for n, w in sets.items()}


def train_all(sets, y_std, seeds=SEEDS, epochs=40):
    inputs = {"": sets, " +day": with_day(sets)}
    models = {}
    for suffix, s in inputs.items():
        for seed in seeds:
            for kind in ("ridge", "trees"):
                models[(kind + suffix, seed)] = WindowModel(kind, seed).fit(s["train"]["X"].astype(np.float32), s["train"]["y"])
            for name, lam in (("GRU data-only", 0.0), ("GRU physics", 1.0)):
                model, _ = sd.fit_dropout(s, y_std, seed, lam, lam, epochs=epochs)
                models[(name + suffix, seed)] = model
                print(f"  trained {name}{suffix}, seed {seed}", flush=True)
    return models


def predict_change(name, model, win, mask_combo, y_std):
    """Predicted change in metres with the sensors in mask_combo blanked for the whole window."""
    X = win["X"].astype(np.float32)
    if name.endswith("+day"):
        X = add_day(X, win["day"]).astype(np.float32)
    mask = np.zeros((len(X), 3), dtype=bool)
    mask[:, list(mask_combo)] = True
    X = sd.mask_sensors(torch.as_tensor(X), torch.as_tensor(mask)).numpy()
    if isinstance(model, WindowModel):
        return model.predict(X)
    return tg.predict(model, X) * y_std


def evaluate(models, sets, frames, y_std, splits):
    """One row per split, model, post-processing, seed and number of failed sensors (mean over which ones failed)."""
    clean = bl.clean(frames["train"])
    classical = bl.ClassicalBaseline().fit(clean[bl.usable(clean)])
    combos = {0: [()], 1: [(0,), (1,), (2,)], 2: [(0, 1), (0, 2), (1, 2)]}
    rows = []
    for split in splits:
        win = sets[split]
        for r in fe.evaluate_classical(classical, frames[split], win):
            if r["k_failed"] < 3:
                rows.append(dict(split=split, model="classical", post="none", seed=0, k_failed=r["k_failed"],
                                 **{m: r[m] for m in METRICS}))
        for (name, seed), model in models.items():
            for k, group in combos.items():
                preds = [predict_change(name, model, win, c, y_std) for c in group]
                for how in ("none", "clip", "clip+runmin"):
                    for p in preds:
                        rows.append(dict(split=split, model=name, post=how, seed=seed, k_failed=k,
                                         **score(post_process(p, win, how), win)))
        print(f"  scored {split}", flush=True)
    runs = pd.DataFrame(rows)
    return runs.groupby(["split", "model", "post", "k_failed", "seed"], as_index=False)[METRICS].mean()


# ------------------------------------------------------------------ how much the choice of furnaces matters
def furnace_bootstrap(y, pred_a, pred_b, furnace, n_boot=2000, seed=0):
    """95% interval for R2(a) - R2(b), resampling whole furnaces (windows of one furnace are not independent).
    y, pred_a, pred_b: (n,) arrays for one target."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(furnace == f) for f in np.unique(furnace)]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(bl.metrics(y[idx], pred_a[idx])["R2"] - bl.metrics(y[idx], pred_b[idx])["R2"])
    return np.percentile(diffs, [2.5, 97.5])


def intervals(saved, sets, a="trees +day", b="GRU physics +day"):
    """a minus b on each final split, all sensors working, predictions averaged over seeds, no post-processing."""
    rows = []
    for split in SPLITS_FINAL:
        win = sets[split]
        pa, pb = (np.mean([predict_change(n, saved["models"][(n, s)], win, (), saved["y_std"]) for s in SEEDS], axis=0)
                  for n in (a, b))
        for j, target in enumerate(METRICS[:3]):
            low, high = furnace_bootstrap(win["y"][:, j], pa[:, j], pb[:, j], win["scenario"])
            diff = bl.metrics(win["y"][:, j], pa[:, j])["R2"] - bl.metrics(win["y"][:, j], pb[:, j])["R2"]
            rows.append(dict(split=split, a=a, b=b, target=target, r2_a_minus_b=diff, low95=low, high95=high))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ data and run
def make_fresh():
    """New furnaces from the training ranges and from the out-of-distribution conductivity range."""
    frames = {"fresh": pd.concat([md.make_furnace(s) for s in FRESH_SEEDS["fresh"]], ignore_index=True)}
    old = sim.K_C_RANGE
    sim.K_C_RANGE = md.OOD_K_C_RANGE
    try:
        frames["fresh_ood"] = pd.concat([md.make_furnace(s) for s in FRESH_SEEDS["fresh_ood"]], ignore_index=True)
    finally:
        sim.K_C_RANGE = old
    keep = md.ID_COLUMNS + md.INPUT_COLUMNS + md.LABEL_COLUMNS
    return {n: f[keep] for n, f in frames.items()}


def window_sets(frames, scaler):
    sets = {n: wd.build_windows(f, sd.LENGTH, sd.STRIDE) for n, f in frames.items()}
    for w in sets.values():
        w["X"] = wd.apply_scaler(w["X"], scaler)
    return sets


def save(runs, prefix):
    os.makedirs("figures", exist_ok=True)
    runs.round(5).to_csv(prefix + "_runs.csv", index=False)
    table = runs.groupby(["split", "model", "post", "k_failed"])[METRICS].mean()
    table.round(4).to_csv(prefix + "_scores.csv")
    pd.set_option("display.width", 200)
    print(table.xs(0, level="k_failed").round(3).to_string())


def main(argv):
    final = "--final" in argv
    prefix = os.path.join("figures", "followup_final" if final else "followup_val")
    if final:
        fe.check_final_allowed(prefix + "_scores.csv", "--again" in argv)
        with open(MODEL_FILE, "rb") as f:                      # written by the validation run on this machine
            saved = pickle.load(f)
        names = ["train"] + SPLITS_FINAL
        frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "test", "test_ood")}
        frames.update(make_fresh())
        sets = window_sets({n: frames[n] for n in names}, saved["scaler"])
        save(evaluate(saved["models"], sets, frames, saved["y_std"], SPLITS_FINAL), prefix)
        table = intervals(saved, sets)
        table.round(4).to_csv(prefix + "_intervals.csv", index=False)
        print(table.round(3).to_string(index=False))
        return
    frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "val")}
    sets, scaler, y_std = wd.make_window_sets(frames, length=sd.LENGTH, stride=sd.STRIDE)
    models = train_all(sets, y_std)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"models": models, "scaler": scaler, "y_std": y_std}, f)
    save(evaluate(models, sets, frames, y_std, ["val"]), prefix)


if __name__ == "__main__":
    main(sys.argv[1:])
