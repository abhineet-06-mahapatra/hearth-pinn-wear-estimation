"""
residual_experiment.py  (Week 12)
Does a heat-conduction residual help the network?  Trains the same GRU (window 60, hidden 64, random sensor masking) with four losses

    data only          : mean squared error on the labelled windows
    rules              : + bounds penalty + no-regrowth penalty              (the physics-informed network of Weeks 6 to 8)
    residual           : + heat-conduction residual (heat_residual.py)
    rules + residual   : both

and, because a physics term is most useful when labels are scarce, repeats everything with only a share of the training furnaces
labelled (wear labels are rare in real furnaces; thermocouple readings are not). Furnaces without labels still contribute through
the rules and the residual, which need only the readings and the day-0 thickness (y0). Day-0 thicknesses are assumed known for every
furnace, the same assumption as everywhere else in the project.

Selection: all choices (loss weight lambda_r, epochs) are made on VALIDATION furnaces only. The validation set used for early stopping
shrinks with the label share (at least 5 of the 30 furnaces), so a low-label run does not get a full set of labels for free.

Every finished run is saved to figures/residual_runs.csv, so an interrupted run resumes.
Run from the repo folder:
    python simulator/residual_experiment.py --tune          lambda_r sweep, one seed, all labels, validation furnaces
    python simulator/residual_experiment.py                 main study: label shares 1.0, 0.25, 0.1; 3 seeds; four losses
    python simulator/residual_experiment.py --final         score the saved models ONCE on 50 new furnaces nobody has looked at
                                                            (seeds 5000+ and 6000+); refuses to run a second time
Options: --lam-r 0.01 (overrides the tuned weights) --fracs 1.0,0.25,0.1 --seeds 3 --epochs 40 --quick
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import baselines as bl  # noqa: E402
import final_evaluation as fe  # noqa: E402
import followup as fu  # noqa: E402
import hearth_simulator_v2 as sim  # noqa: E402
import heat_residual as hr  # noqa: E402
import make_dataset as md  # noqa: E402
import physics_loss as pl  # noqa: E402
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402
import train_pinn as tp  # noqa: E402
import windows as wd  # noqa: E402

LENGTH, HIDDEN, STRIDE = tp.LENGTH, tp.HIDDEN, tp.STRIDE
RUNS_FILE = os.path.join("figures", "residual_runs.csv")
SCORES_FILE = os.path.join("figures", "residual_scores.csv")
TUNE_FILE = os.path.join("figures", "residual_tune.csv")
METRICS = ["skull", "iso", "wall", "bounds_violation", "regrowth"]
METHODS = {                              # name -> (lam_bounds, lam_mono, use_residual)
    "data only": (0.0, 0.0, False),
    "rules": (1.0, 1.0, False),
    "residual": (0.0, 0.0, True),
    "rules + residual": (1.0, 1.0, True),
}
# Loss weight of the residual, chosen on validation furnaces (figures/residual_tune.csv: one seed, all labels, best mean R2 over the three
# targets among 0.001 ... 1.0; both optima are interior). Override for both with --lam-r.
LAMBDA_R = {"residual": 0.003, "rules + residual": 0.01}
RUN_COLUMNS = ["frac", "method", "lam_r", "seed", "k_failed"] + METRICS
MODEL_FILE = os.path.join("data", "residual_models.pkl")
FRESH2_SEEDS = {"fresh2": range(5000, 5030), "fresh2_ood": range(6000, 6020)}       # not used by any earlier script
FINAL_SPLITS = ["fresh2", "fresh2_ood", "test", "test_ood"]                          # the last two were already seen in Weeks 8 and 12
FINAL_PREFIX = os.path.join("figures", "residual_final")


class PhysGRU(tg.GRUNet):
    """The usual GRU. forward() returns the three wear estimates (so every existing evaluation function works unchanged);
    forward_full() also returns the raw latent outputs the heat-conduction residual needs."""
    def __init__(self, n_in=9, hidden=HIDDEN):
        super().__init__(n_in, hidden, 1, 3)
        self.latent_head = torch.nn.Linear(hidden, hr.N_LATENT)

    def forward_full(self, x):
        out, _ = self.gru(x)
        last = out[:, -1]
        return self.head(last), self.latent_head(last)

    def forward(self, x):
        return self.forward_full(x)[0]


def choose_labelled(scenarios, frac, seed, minimum=1):
    """Furnaces whose wear labels may be used. Same choice for every method with the same seed and share (paired comparison)."""
    ids = np.unique(scenarios)
    n = max(minimum, int(np.ceil(frac * len(ids))))
    return set(np.random.default_rng(10_000 + seed).choice(ids, size=n, replace=False).tolist())


def readings_from_scaled(Xb, scaler):
    """Last-day readings in C and missing flags from (masked) scaled windows (N, L, 9)."""
    mean = torch.as_tensor(scaler["mean"][3:6], dtype=torch.float32)
    std = torch.as_tensor(scaler["std"][3:6], dtype=torch.float32)
    return Xb[:, -1, 3:6] * std + mean, Xb[:, -1, 6:9]


def fit_residual(sets, y_std, scaler, seed, lam_b, lam_m, lam_r, frac=1.0, hidden=HIDDEN, epochs=40, patience=6, lr=2e-3,
                 batch=128, p_mask=sd.P_MASK):
    """Like sensor_dropout.fit_dropout, with (i) the data loss restricted to windows of labelled furnaces and (ii) the optional
    heat-conduction residual on ALL windows. Returns (model, history, n_labelled_furnaces)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = sets["train"], sets["val"]
    labelled = choose_labelled(tr["scenario"], frac, seed)
    w_lab = torch.as_tensor(np.isin(tr["scenario"], list(labelled)), dtype=torch.float32)
    X = torch.as_tensor(tr["X"], dtype=torch.float32)
    Y = torch.as_tensor(tr["y"] / y_std, dtype=torch.float32)
    Y0 = torch.as_tensor(tr["y0"], dtype=torch.float32)
    ystd_t = torch.as_tensor(y_std, dtype=torch.float32)
    nxt = wd.pair_index(tr["scenario"], tr["day"], STRIDE)
    idx_all = np.flatnonzero(nxt >= 0)
    # early stopping on a share of the validation furnaces that shrinks with the label share
    val_ids = choose_labelled(va["scenario"], frac, seed + 500, minimum=5)
    keep = np.isin(va["scenario"], list(val_ids))
    Xva = torch.as_tensor(va["X"][keep], dtype=torch.float32)
    val_mask = torch.as_tensor(sd.random_training_mask(len(Xva), np.random.default_rng(sd.VAL_MASK_SEED), p_mask))
    Xva_masked = sd.mask_sensors(Xva, val_mask).numpy()
    yva = va["y"][keep] / y_std
    model = PhysGRU(X.shape[-1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, since, hist = float("inf"), None, 0, []
    for _ in range(epochs):
        model.train()
        order = rng.permutation(idx_all)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            mask = torch.as_tensor(sd.random_training_mask(len(idx), rng, p_mask))
            Xb = sd.mask_sensors(X[idx], mask)
            opt.zero_grad()
            pred, raw = model.forward_full(Xb)
            w = w_lab[idx]
            data = (((pred - Y[idx]) ** 2).mean(dim=1) * w).sum() / torch.clamp(w.sum(), min=1.0)
            loss = data
            if lam_b > 0:
                loss = loss + lam_b * pl.bounds_penalty(pred, Y0[idx], ystd_t)
            if lam_m > 0:
                later = model(sd.mask_sensors(X[nxt[idx]], mask))
                loss = loss + lam_m * pl.no_regrowth_penalty(pred, later, ystd_t)
            if lam_r > 0:
                absolute = pl.to_absolute(pred, Y0[idx], ystd_t)
                tc_obs, tc_missing = readings_from_scaled(Xb, scaler)
                loss = loss + lam_r * hr.residual_loss(absolute[:, 0], absolute[:, 1], absolute[:, 2], raw, tc_obs, tc_missing)
            loss.backward()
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
    return model, hist, len(labelled)


def load_sets(quick=False):
    frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "val")}      # test sets are never loaded here
    if quick:
        keep = sorted(frames["train"].scenario.unique())[:40]
        frames["train"] = frames["train"][frames["train"].scenario.isin(keep)]
    return wd.make_window_sets(frames, length=LENGTH, stride=STRIDE)


def run_one(sets, y_std, scaler, method, frac, seed, lam_r, epochs):
    lam_b, lam_m, use_res = METHODS[method]
    lam = lam_r if use_res else 0.0
    model, hist, n_lab = fit_residual(sets, y_std, scaler, seed, lam_b, lam_m, lam, frac=frac, epochs=epochs)
    rows = sd.evaluate_dropout(model, sets["val"], y_std)
    return [dict(frac=frac, method=method, lam_r=lam, seed=seed, **r) for r in rows], len(hist), n_lab, model


def append_rows(path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return {(float(r.frac), r.method, float(r.lam_r), int(r.seed)) for r in d.drop_duplicates(["frac", "method", "lam_r", "seed"]).itertuples()}


def summarise(path=RUNS_FILE, out=SCORES_FILE):
    d = pd.read_csv(path)
    table = d.groupby(["frac", "method", "k_failed"])[METRICS].agg(["mean", "std"]).round(4)
    table.to_csv(out)
    return d


# ------------------------------------------------------------------ one-shot scoring on new furnaces
def make_fresh2():
    """New furnaces from the training ranges (seeds 5000+) and from the out-of-distribution conductivity range (seeds 6000+)."""
    frames = {"fresh2": pd.concat([md.make_furnace(s) for s in FRESH2_SEEDS["fresh2"]], ignore_index=True)}
    old = sim.K_C_RANGE
    sim.K_C_RANGE = md.OOD_K_C_RANGE
    try:
        frames["fresh2_ood"] = pd.concat([md.make_furnace(s) for s in FRESH2_SEEDS["fresh2_ood"]], ignore_index=True)
    finally:
        sim.K_C_RANGE = old
    keep = md.ID_COLUMNS + md.INPUT_COLUMNS + md.LABEL_COLUMNS
    return {n: f[keep] for n, f in frames.items()}


def load_model(state):
    model = PhysGRU(9, HIDDEN)
    model.load_state_dict(state)
    return model


def final(argv):
    """Score every saved network once on the new furnaces. Nothing is retrained and nothing is tuned here."""
    fe.check_final_allowed(FINAL_PREFIX + "_scores.csv", "--again" in argv)
    with open(MODEL_FILE, "rb") as f:
        saved = pickle.load(f)
    scaler, y_std = saved["scaler"], saved["y_std"]
    frames = {n: pd.read_csv(os.path.join("data", f"{n}.csv")) for n in ("train", "test", "test_ood")}
    frames.update(make_fresh2())
    sets = fu.window_sets({n: frames[n] for n in ["train"] + FINAL_SPLITS}, scaler)
    rows = []
    for split in FINAL_SPLITS:
        for (frac, method, seed), state in saved["models"].items():
            for r in sd.evaluate_dropout(load_model(state), sets[split], y_std):
                if r["k_failed"] < 3:
                    rows.append(dict(split=split, frac=frac, method=method, seed=seed, **r))
        print(f"  scored {split}", flush=True)
    runs = pd.DataFrame(rows)
    runs.round(5).to_csv(FINAL_PREFIX + "_runs.csv", index=False)
    table = runs.groupby(["split", "frac", "method", "k_failed"])[METRICS].mean()
    table.round(4).to_csv(FINAL_PREFIX + "_scores.csv")
    intervals = final_intervals(saved, sets)
    intervals.round(4).to_csv(FINAL_PREFIX + "_intervals.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.xs(0, level="k_failed").round(3).to_string())
    print(intervals.round(3).to_string(index=False))
    print(f"\nSaved {FINAL_PREFIX}_runs.csv, _scores.csv and _intervals.csv.")


def final_intervals(saved, sets, a="rules + residual", b="rules"):
    """R2(a) - R2(b) with a 95% interval from resampling whole furnaces. Predictions are averaged over seeds."""
    rows = []
    seeds = sorted({k[2] for k in saved["models"]})
    for split in FINAL_SPLITS:
        win = sets[split]
        for frac in sorted({k[0] for k in saved["models"]}):
            preds = {}
            for m in (a, b):
                preds[m] = np.mean([tg.predict(load_model(saved["models"][(frac, m, s)]), win["X"]) * saved["y_std"] for s in seeds], axis=0)
            for j, target in enumerate(METRICS[:3]):
                low, high = fu.furnace_bootstrap(win["y"][:, j], preds[a][:, j], preds[b][:, j], win["scenario"])
                diff = bl.metrics(win["y"][:, j], preds[a][:, j])["R2"] - bl.metrics(win["y"][:, j], preds[b][:, j])["R2"]
                rows.append(dict(split=split, frac=frac, a=a, b=b, target=target, r2_a_minus_b=diff, low95=low, high95=high))
    return pd.DataFrame(rows)


def main(argv):
    arg = lambda k, dflt: type(dflt)(argv[argv.index(k) + 1]) if k in argv else dflt
    if "--final" in argv:
        return final(argv)
    quick, tune = "--quick" in argv, "--tune" in argv
    epochs = arg("--epochs", 4 if quick else 40)
    n_seeds = arg("--seeds", 1 if quick else 3)
    lam_override = arg("--lam-r", 0.0)
    fracs = [float(v) for v in arg("--fracs", "1.0,0.25,0.1").split(",")]
    sets, scaler, y_std = load_sets(quick)
    print(f"windows: train {sets['train']['X'].shape}, val {sets['val']['X'].shape}", flush=True)
    os.makedirs("figures", exist_ok=True)
    if tune:
        path, plan = TUNE_FILE, [(1.0, m, lam, 0) for m in ("residual", "rules + residual") for lam in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
        plan.insert(0, (1.0, "data only", 0.0, 0))
        plan.insert(1, (1.0, "rules", 0.0, 0))
    else:
        path = RUNS_FILE
        lam_of = lambda m: (lam_override or LAMBDA_R[m]) if METHODS[m][2] else 0.0
        plan = [(f, m, lam_of(m), s) for f in fracs for s in range(n_seeds) for m in METHODS]
    finished = done_keys(path)
    saved = {"models": {}, "scaler": scaler, "y_std": y_std}
    if not tune and os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            saved = pickle.load(f)
    for frac, method, lam, seed in plan:
        if (frac, method, lam, seed) in finished:
            continue
        t = time.time()
        rows, n_epochs, n_lab, model = run_one(sets, y_std, scaler, method, frac, seed, lam, epochs)
        if not tune:                                       # keep the trained network, so --final does not retrain anything
            saved["models"][(frac, method, seed)] = {k: v.clone() for k, v in model.state_dict().items()}
            with open(MODEL_FILE, "wb") as f:
                pickle.dump(saved, f)
        append_rows(path, rows)
        r0 = [r for r in rows if r["k_failed"] == 0][0]
        print(f"  frac {frac:4.2f} ({n_lab:3d} furnaces labelled)  {method:17s} lam_r {lam:5g} seed {seed}: {n_epochs:2d} epochs, "
              f"{time.time() - t:3.0f} s, R2 skull/iso/wall {r0['skull']:.3f} {r0['iso']:.3f} {r0['wall']:.3f}, impossible {100 * r0['bounds_violation']:.0f}%",
              flush=True)
    if not tune:
        summarise()
        print(f"\nSaved {RUNS_FILE} and {SCORES_FILE}. Test sets were not used.")


if __name__ == "__main__":
    main(sys.argv[1:])
