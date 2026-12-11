"""
export_models.py  (Week 9, dashboard)
Prepares the two things the dashboard needs and saves them in dashboard/assets/ so the app runs WITHOUT PyTorch and
without the (git-ignored) data CSV files:

  1. Two trained networks, as NumPy weights: the data-only GRU and the physics-informed GRU. They are trained exactly as in
     sensor_dropout.py (window 60, hidden 64, same optimiser and early stopping, random sensor masking), ONE seed each, on the
     train furnaces, with early stopping on the validation furnaces. Test furnaces are never used for training or stopping.
     The classical baseline (four fitted numbers) is saved too.
  2. A small replay sample: 6 test furnaces and 2 out-of-distribution furnaces (daily readings and true labels), so the app can
     replay furnaces the networks never saw.

The dashboard models are a DEMONSTRATION (one seed). The numbers in the report come from the 3-seed experiments in figures/.

Run from the repo folder after  python simulator/make_dataset.py :
    python dashboard/export_models.py                 (about 5 to 10 minutes on a laptop CPU)
Options: --data-dir data  --seed 0  --epochs 40  --quick (tiny and fast, for checking the setup)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "simulator"))
import baselines as bl  # noqa: E402
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402
import windows as wd  # noqa: E402

ASSETS = os.path.join(HERE, "assets")
KEYS = {"gru.weight_ih_l0": "w_ih", "gru.weight_hh_l0": "w_hh", "gru.bias_ih_l0": "b_ih", "gru.bias_hh_l0": "b_hh",
        "head.weight": "w_out", "head.bias": "b_out"}


def numpy_gru_forward(w, X):
    """The GRU of train_gru.GRUNet in plain NumPy (same equations as PyTorch). X: (N, L, 9) -> (N, 3). The app uses its own copy."""
    H = w["w_hh"].shape[1]
    h = np.zeros((len(X), H))
    sig = lambda a: 1.0 / (1.0 + np.exp(-a))
    for t in range(X.shape[1]):
        gi = X[:, t] @ w["w_ih"].T + w["b_ih"]
        gh = h @ w["w_hh"].T + w["b_hh"]
        r = sig(gi[:, :H] + gh[:, :H])
        z = sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * n + z * h
    return h @ w["w_out"].T + w["b_out"]


def save_model(model, path):
    state = {KEYS[k]: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    np.savez_compressed(path, **state)
    return state


def pick_furnaces(df, n):
    """n furnaces spread evenly over the day-0 remaining wall (so the sample has thick and thin walls)."""
    day0 = df[df.day == 0].sort_values("remaining_m")
    ids = day0.scenario.to_numpy()
    idx = np.unique(np.linspace(0, len(ids) - 1, n).round().astype(int))
    return [int(ids[i]) for i in idx]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    epochs = 2 if a.quick else a.epochs
    os.makedirs(ASSETS, exist_ok=True)

    # training furnaces and validation furnaces only (the test sets are not loaded for training)
    frames = {s: pd.read_csv(os.path.join(a.data_dir, f"{s}.csv")) for s in ("train", "val")}
    sets, scaler, y_std = wd.make_window_sets(frames, sd.LENGTH, sd.STRIDE)
    np.savez(os.path.join(ASSETS, "scaler.npz"), mean=scaler["mean"], std=scaler["std"], y_std=y_std)

    # networks: data only (lambda 0,0) and both physics terms (lambda 1,1)
    for name, (lb, lm) in {"gru_data_only": (0.0, 0.0), "gru_physics": (1.0, 1.0)}.items():
        model, hist = sd.fit_dropout(sets, y_std, a.seed, lb, lm, epochs=epochs)
        state = save_model(model, os.path.join(ASSETS, f"{name}.npz"))
        # check: the NumPy forward pass must reproduce PyTorch
        Xv = sets["val"]["X"][:300]
        ref = tg.predict(model, Xv)
        err = float(np.abs(numpy_gru_forward(state, Xv.astype(np.float64)) - ref).max())
        print(f"{name}: {len(hist)} epochs, best val loss {min(hist):.4f}, max |numpy - torch| = {err:.2e}")
        assert err < 1e-4, "NumPy forward pass does not match PyTorch"

    # classical baseline: four numbers
    train = bl.clean(frames["train"])
    clf = bl.ClassicalBaseline().fit(train[bl.usable(train)])
    json.dump({"iso_fit": clf.iso_fit.tolist(), "rem_fit": clf.rem_fit.tolist(), "skull_mean": clf.skull_mean},
              open(os.path.join(ASSETS, "classical.json"), "w"), indent=1)

    # replay sample: furnaces the networks never saw
    cols = ["scenario", "day", "TC1", "TC2", "TC3", "skull_m", "iso1150_m", "remaining_m", "ceramic_m", "carbon_m", "T_hotmetal", "h_eff"]
    parts = []
    for split, n in (("test", 6), ("test_ood", 2)):
        df = pd.read_csv(os.path.join(a.data_dir, f"{split}.csv"))
        keep = pick_furnaces(df, n)
        d = df[df.scenario.isin(keep)][cols].copy()
        d.insert(0, "split", split)
        parts.append(d)
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.round({"TC1": 2, "TC2": 2, "TC3": 2, "skull_m": 4, "iso1150_m": 4, "remaining_m": 4, "ceramic_m": 4,
                           "carbon_m": 4, "T_hotmetal": 1, "h_eff": 1})
    sample.to_csv(os.path.join(HERE, "replay_sample.csv"), index=False)
    print("replay sample:", sample.groupby("split").scenario.nunique().to_dict(), "furnaces,", len(sample), "rows")


if __name__ == "__main__":
    main()
