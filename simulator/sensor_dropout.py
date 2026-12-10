"""
sensor_dropout.py  (Week 7)
The headline experiment: how well do the data-only network and the physics-informed network cope when thermocouples fail?

Both networks are trained the same way as in train_pinn.py (window 60, hidden 64, same optimiser, early stopping, seeds), with one
addition that the project rules already require for both of them: RANDOM SENSOR MASKING DURING TRAINING. In about half of the
training windows, 1 or 2 of the 3 thermocouples are blanked for the whole window (readings set to 0 after scaling, missing flag set
to 1, exactly how the loader represents an outage). Masking is the same for both networks, so any difference comes from the physics.

Early stopping uses the ordinary data loss on VALIDATION furnaces with a fixed set of masked windows (the same for every setting).

Evaluation (validation furnaces only; test sets are never loaded): for k = 0, 1, 2, 3 failed sensors, blank every combination of k
sensors for the whole window, score each, and average over the combinations. k = 3 means no information at all, a floor.
The table keeps k = 3 as a floor, but the plot shows k = 0 to 2 only: the networks are never trained with all sensors blank.
Reported per target: R2, plus how often predictions break the two physical facts (impossible values, wall regrowth).

Every finished run is saved to figures/dropout_runs.csv, so an interrupted run resumes.
Run from the repo folder:   python simulator/sensor_dropout.py          (roughly 10 to 20 minutes)
Options: --seeds 3 --epochs 40 --configs 0:0,1:1 --quick
Writes figures/dropout_runs.csv, figures/dropout_scores.csv, figures/dropout_robustness.png
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import physics_loss as pl  # noqa: E402
import train_gru as tg  # noqa: E402
import train_pinn as tp  # noqa: E402
import windows as wd  # noqa: E402

LENGTH, HIDDEN, STRIDE = tp.LENGTH, tp.HIDDEN, tp.STRIDE
N_SENSORS = 3
P_MASK = 0.5                      # share of training windows that get some sensors blanked
VAL_MASK_SEED = 999               # fixed masks for the early-stopping check, identical for every setting
DEFAULT_CONFIGS = "0:0,1:1"       # data only, and both physics terms
RUNS_FILE = os.path.join("figures", "dropout_runs.csv")
SCORES_FILE = os.path.join("figures", "dropout_scores.csv")
PLOT_FILE = os.path.join("figures", "dropout_robustness.png")
RUN_COLUMNS = ["lam_bounds", "lam_mono", "seed", "k_failed", "skull", "iso", "wall", "bounds_violation", "regrowth"]


def mask_sensors(X, mask):
    """Blank sensors in scaled windows. X: tensor (N, L, 9) with channels [3 changes, 3 levels, 3 missing flags].
    mask: bool tensor (N, 3), True = that sensor is out for the whole window. Returns a copy; X is not changed.
    A blanked sensor has change = level = 0 (the scaled value of 'no reading') and missing flag = 1."""
    X = X.clone()
    m = mask.to(X.dtype)[:, None, :]                   # (N, 1, 3)
    keep = 1.0 - m
    X[:, :, 0:3] = X[:, :, 0:3] * keep
    X[:, :, 3:6] = X[:, :, 3:6] * keep
    X[:, :, 6:9] = torch.maximum(X[:, :, 6:9], m.expand(-1, X.shape[1], -1))
    return X


def random_training_mask(n, rng, p=P_MASK):
    """Bool array (n, 3). Each window is hit with probability p; a hit window loses 1 or 2 sensors (never all 3), chosen at random."""
    mask = np.zeros((n, N_SENSORS), dtype=bool)
    for i in np.flatnonzero(rng.random(n) < p):
        k = int(rng.integers(1, N_SENSORS))            # 1 or 2
        mask[i, rng.choice(N_SENSORS, size=k, replace=False)] = True
    return mask


def fit_dropout(sets, y_std, seed, lam_b, lam_m, hidden=HIDDEN, epochs=40, patience=6, lr=2e-3, batch=128, p_mask=P_MASK):
    """Same as train_pinn.fit_pinn, plus random sensor masking of every training batch (the pair of windows used by the
    no-regrowth term gets the same mask, since the same sensors are out)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = sets["train"], sets["val"]
    X = torch.as_tensor(tr["X"], dtype=torch.float32)
    Y = torch.as_tensor(tr["y"] / y_std, dtype=torch.float32)
    Y0 = torch.as_tensor(tr["y0"], dtype=torch.float32)
    ystd_t = torch.as_tensor(y_std, dtype=torch.float32)
    nxt = wd.pair_index(tr["scenario"], tr["day"], STRIDE)
    idx_all = np.flatnonzero(nxt >= 0)
    Xva = torch.as_tensor(va["X"], dtype=torch.float32)
    val_mask = torch.as_tensor(random_training_mask(len(Xva), np.random.default_rng(VAL_MASK_SEED), p_mask))
    Xva_masked = mask_sensors(Xva, val_mask).numpy()
    yva = va["y"] / y_std
    model = tg.GRUNet(X.shape[-1], hidden, 1, 3)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, since, hist = float("inf"), None, 0, []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(idx_all)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            mask = torch.as_tensor(random_training_mask(len(idx), rng, p_mask))
            opt.zero_grad()
            pred = model(mask_sensors(X[idx], mask))
            later = model(mask_sensors(X[nxt[idx]], mask)) if lam_m > 0 else None
            out = pl.combined_loss(pred, Y[idx], Y0[idx], ystd_t, pred_later=later, lam_bounds=lam_b, lam_mono=lam_m)
            out["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_loss = float(np.mean((tg.predict(model, Xva_masked) - yva) ** 2))
        hist.append(val_loss)
        if val_loss < best - 1e-5:
            best, since = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


def evaluate_combos(model, va, y_std):
    """Score a model on windows (validation or test) for EVERY combination of failed sensors: none, each single sensor, each pair, all
    three (8 combinations). Returns a list of dicts with the failed sensors as a tuple of indices (0 = TC1, 1 = TC2, 2 = TC3)."""
    X = torch.as_tensor(va["X"], dtype=torch.float32)
    nxt = wd.pair_index(va["scenario"], va["day"], STRIDE)
    rows = []
    for k in range(N_SENSORS + 1):
        for combo in itertools.combinations(range(N_SENSORS), k):
            mask = np.zeros((len(X), N_SENSORS), dtype=bool)
            mask[:, list(combo)] = True
            pred = tg.predict(model, mask_sensors(X, torch.as_tensor(mask)).numpy()) * y_std
            r2 = tg.r2_per_target(va["y"], pred)
            b, g = tp.violation_rates(va["y0"] + pred, pred[:, 2], nxt)
            rows.append(dict(combo=combo, k_failed=k, skull=r2[0], iso=r2[1], wall=r2[2], bounds_violation=b, regrowth=g))
    return rows


def evaluate_dropout(model, va, y_std):
    """Score a model with k = 0..3 sensors failed. Returns a list of dicts, one per k, averaged over the combinations of which
    k sensors failed."""
    combos = pd.DataFrame(evaluate_combos(model, va, y_std))
    means = combos.groupby("k_failed")[["skull", "iso", "wall", "bounds_violation", "regrowth"]].mean()
    return [dict(k_failed=int(k), **{c: float(v) for c, v in row.items()}) for k, row in means.iterrows()]


def summarise(runs, configs, n_seeds):
    wanted = set(configs)
    sel = runs[[(r.lam_bounds, r.lam_mono) in wanted and int(r.seed) < n_seeds for r in runs.itertuples()]]
    return sel.groupby(["lam_bounds", "lam_mono", "k_failed"])[["skull", "iso", "wall", "bounds_violation", "regrowth"]].agg(["mean", "std"])


def label(lam_b, lam_m):
    return {(0.0, 0.0): "data only", (1.0, 1.0): "physics-informed (both terms)",
            (1.0, 0.0): "bounds term only", (0.0, 1.0): "no-regrowth term only"}.get((float(lam_b), float(lam_m)), f"bounds {lam_b:g}, mono {lam_m:g}")


def plot(table, configs, path=PLOT_FILE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("skull", "Skull change, R2"), ("iso", "1150 C distance change, R2"), ("wall", "Wall change, R2"),
              ("bounds_violation", "Impossible predictions (share of windows)")]
    styles = [("#1b6ca8", "o", "-"), ("#d95f02", "s", "--"), ("#4d9221", "^", "-."), ("#7b3294", "D", ":")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (col, title) in zip(axes.ravel(), panels):
        for (lam_b, lam_m), (colour, marker, ls) in zip(configs, styles):
            t = table.loc[(lam_b, lam_m)]
            t = t[t.index < N_SENSORS]          # k = 3 (no information) is left out: the models never saw it in training
            ax.errorbar(t.index, t[(col, "mean")], yerr=t[(col, "std")].fillna(0), color=colour, marker=marker, linestyle=ls,
                        capsize=3, label=label(lam_b, lam_m))
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(N_SENSORS))
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("thermocouples failed (out of 3)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Robustness to thermocouple failure (validation furnaces, simulated data; bars = std over 3 seeds)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv):
    arg = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    quick = "--quick" in argv
    n_seeds = arg("--seeds", 1 if quick else 3)
    epochs = arg("--epochs", 3 if quick else 40)
    configs = tp.parse_configs(arg("--configs", "0:0,1:1"))
    hidden = 16 if quick else HIDDEN
    frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "val")}      # test sets are never loaded
    if quick:
        keep = sorted(frames["train"].scenario.unique())[:40]
        frames["train"] = frames["train"][frames["train"].scenario.isin(keep)]
    sets, scaler, y_std = wd.make_window_sets(frames, length=LENGTH, stride=STRIDE)
    os.makedirs("figures", exist_ok=True)
    runs = pd.read_csv(RUNS_FILE) if os.path.exists(RUNS_FILE) and not quick else pd.DataFrame(columns=RUN_COLUMNS)
    done = {(r.lam_bounds, r.lam_mono, int(r.seed)) for r in runs.itertuples()}
    for lam_b, lam_m in configs:
        for seed in range(n_seeds):
            if (lam_b, lam_m, seed) in done:
                continue
            t = time.time()
            model, _ = fit_dropout(sets, y_std, seed, lam_b, lam_m, hidden=hidden, epochs=epochs)
            rows = [dict(lam_bounds=lam_b, lam_mono=lam_m, seed=seed, **r) for r in evaluate_dropout(model, sets["val"], y_std)]
            runs = pd.concat([runs, pd.DataFrame(rows)], ignore_index=True)
            if not quick:
                runs.to_csv(RUNS_FILE, index=False)
            r0, r2 = rows[0], rows[2]
            print(f"  bounds {lam_b:g} mono {lam_m:g} seed {seed}: R2 skull/iso/wall with 0 failed "
                  f"{r0['skull']:.2f}/{r0['iso']:.2f}/{r0['wall']:.2f}, with 2 failed {r2['skull']:.2f}/{r2['iso']:.2f}/{r2['wall']:.2f}  "
                  f"({time.time() - t:.0f} s)", flush=True)
    table = summarise(runs, configs, n_seeds)
    pd.set_option("display.width", 220)
    print("\nValidation results by number of failed thermocouples (mean, std over seeds)")
    print(table.round(3).to_string())
    if not quick:
        table.round(4).to_csv(SCORES_FILE)
        plot(table, configs)
        print(f"\nSaved {RUNS_FILE}, {SCORES_FILE}, {PLOT_FILE}. Test sets were not used.")


if __name__ == "__main__":
    main(sys.argv[1:])
