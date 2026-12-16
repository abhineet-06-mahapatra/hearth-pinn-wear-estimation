"""
identifiability_check.py  (Week 12)
How much can a steady heat-conduction residual tell us about each wear quantity?

For validation rows with their true skull s, wall w and 1150 C distance d, we ask: if the network proposed a WRONG value of one
of them (the other two kept at the truth), could some physically admissible set of material and boundary parameters (the ranges
in heat_residual.RANGES, five nuisance values plus the ceramic thickness) still reproduce the three thermocouple readings and put
the 1150 C isotherm at the proposed place? If yes, the residual is (almost) zero for that wrong proposal and cannot correct it.

For each row and each error we minimise the residual over the nuisance values (bounded least squares, several starts), using the
same tolerances as the training loss. The share of rows whose best residual stays within one tolerance is the share of errors of that
size that the residual cannot see.

Uses validation furnaces only.   python simulator/identifiability_check.py [--rows 300] [--quick]
Writes figures/identifiability.csv and figures/identifiability.png
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(__file__))
import heat_residual as hr  # noqa: E402

LO = np.array([hr.RANGES[n][0] for n in hr.LATENTS])
HI = np.array([hr.RANGES[n][1] for n in hr.LATENTS])
NOISE = 1.5
ERRORS = {"skull": [-0.10, -0.05, 0.05, 0.10, 0.20], "wall": [-0.40, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.40],
          "iso": [-0.40, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.40]}


def forward_np(x, s, c, b, p):
    """Plain NumPy steady-state temperature at distance x from the cold face (independent of the torch code, used to cross-check it)."""
    k_c, k_cer, k_s, r_back, h = p
    q = (hr.T_HM - hr.T_W) / (1 / h + s / k_s + c / k_cer + b / k_c + r_back)
    seg = (min(max(x, 0.0), b), min(max(x - b, 0.0), c), min(max(x - b - c, 0.0), s))
    return hr.T_W + q * (r_back + seg[0] / k_c + seg[1] / k_cer + seg[2] / k_s)


def residual_vector(theta, s, w, d, tc_obs):
    """theta = [k_c, k_cer, k_s, r_back, h, c]. Residuals divided by their tolerances (same as the training loss)."""
    p, c = theta[:5], min(theta[5], w)
    b = w - c
    r_tc = [(forward_np(x, s, c, b, p) - t) / hr.SIGMA_TC for x, t in zip(hr.TC_POS, tc_obs)]
    total = s + c + b
    dd = min(max(d, 0.0), total)
    r_iso = forward_np(dd, s, c, b, p) - hr.T_SOL
    if dd >= total - 0.01:
        r_iso = max(r_iso, 0.0)
    return np.array(r_tc + [r_iso / hr.SIGMA_ISO])


def best_cost(s, w, d, tc_obs, rng, starts=4):
    """Smallest sum of squared (tolerance-scaled) residuals over the admissible nuisance values."""
    best = np.inf
    for _ in range(starts):
        x0 = np.append(rng.uniform(LO, HI), rng.uniform(0.0, min(0.5, w)))
        res = least_squares(residual_vector, x0, args=(s, w, d, tc_obs), bounds=(np.append(LO, 0.0), np.append(HI, 0.5)))
        best = min(best, 2 * res.cost)
    return best


def main(argv):
    if "--plot-only" in argv:
        return plot(pd.read_csv("figures/identifiability.csv"))
    n_rows = int(argv[argv.index("--rows") + 1]) if "--rows" in argv else (40 if "--quick" in argv else 300)
    df = pd.read_csv(os.path.join("data", "val.csv"))
    df = df[(df.day >= 60) & df[["TC1", "TC2", "TC3"]].notna().all(axis=1)]
    rng = np.random.default_rng(0)
    rows = df.iloc[rng.choice(len(df), n_rows, replace=False)]
    out = []
    for r in rows.itertuples():
        tc = [r.TC1, r.TC2, r.TC3]
        truth = (r.skull_m, r.remaining_m, r.iso1150_m)
        base = best_cost(*truth, tc, rng)
        out.append(dict(kind="none", error=0.0, cost=base))
        for kind, errs in ERRORS.items():
            for e in errs:
                s, w, d = truth
                if kind == "skull":
                    s = s + e
                elif kind == "wall":
                    w = w + e
                else:
                    d = d + e
                if s < 0.0 or w < 0.05 or d < 0.0 or d > s + w + 1e-9:
                    continue                      # an impossible proposal (negative thickness, isotherm outside the stack): the bounds penalty handles it
                out.append(dict(kind=kind, error=e, cost=best_cost(s, w, d, tc, rng)))
    res = pd.DataFrame(out)
    res["unseen"] = res.cost < 3.0                     # three tolerances' worth of squared residual over four terms: not distinguishable
    table = res.groupby(["kind", "error"]).agg(n=("cost", "size"), median_cost=("cost", "median"), share_unseen=("unseen", "mean")).reset_index()
    os.makedirs("figures", exist_ok=True)
    table.round(3).to_csv("figures/identifiability.csv", index=False)
    print(f"{n_rows} validation rows; proposals that would be impossible on their own (negative thickness, isotherm outside the stack) are skipped.")
    print("'unseen' = best residual cost < 3 (within about one tolerance per term).\n")
    for kind in ["none", "skull", "wall", "iso"]:
        t = table[table.kind == kind]
        print(kind)
        for r in t.itertuples():
            print(f"   error {r.error:+.2f} m   rows {r.n:3d}   median cost {r.median_cost:8.2f}   share of rows the residual cannot see {100 * r.share_unseen:5.1f}%")
    plot(table)


def plot(table, min_rows=10):
    """Share of windows in which the residual cannot see an error of a given size. Points backed by fewer than min_rows windows are left out
    (a negative wall error is mostly an impossible proposal, because the isotherm would then lie outside the stack)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    colours = {"skull": "#f47230", "wall": "#257de0", "iso": "#7a7a7a"}
    names = {"skull": "skull", "wall": "remaining wall", "iso": "1150 C distance"}
    base = table[table.kind == "none"].assign(error=0.0)
    for kind in ("skull", "wall", "iso"):
        t = pd.concat([table[(table.kind == kind) & (table.n >= min_rows)], base]).sort_values("error")
        ax.plot(t.error * 100, t.share_unseen * 100, marker="o", ms=4, lw=1.6, color=colours[kind], label=names[kind])
    ax.set_xlabel("error in the proposed value (cm)")
    ax.set_ylabel("share of windows where the\nresidual cannot see the error (%)")
    ax.set_title("Which wrong proposals can a heat-conduction residual rule out?", fontsize=10)
    ax.set_ylim(-3, 103)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("figures/identifiability.png")


if __name__ == "__main__":
    main(sys.argv[1:])
