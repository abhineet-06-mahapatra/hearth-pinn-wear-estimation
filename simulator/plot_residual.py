"""
plot_residual.py  (Week 12)
Figures for the heat-conduction residual study.

    python simulator/plot_residual.py            validation runs  -> figures/residual_val.png
    python simulator/plot_residual.py --final    new furnaces     -> figures/residual_final_fresh2.png, residual_final_fresh2_ood.png

Each panel shows one score against the share of training furnaces that have wear labels. Lines join the mean over seeds, small dots are the
individual seeds, so the spread between seeds is visible next to the differences between methods. All sensors working (k_failed = 0).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = {"data only": "#257de0", "rules": "#f47230", "residual": "#00b894", "rules + residual": "#6a4ce2"}   # validated categorical slots 1, 2, 3, 7
MARKERS = {"data only": "o", "rules": "s", "residual": "^", "rules + residual": "D"}
PANELS = [("skull", "R² skull change", False), ("iso", "R² 1150 °C distance change", False), ("wall", "R² wall change", False),
          ("bounds_violation", "impossible predictions (share of windows)", True)]


def panels(df, title, outfile):
    fracs = sorted(df.frac.unique(), reverse=True)
    pos = {f: i for i, f in enumerate(fracs)}
    methods = [m for m in COLOURS if m in set(df.method)]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), dpi=150)
    for ax, (col, label, is_rate) in zip(axes.ravel(), PANELS):
        for j, m in enumerate(methods):
            d = df[df.method == m]
            offset = (j - (len(methods) - 1) / 2) * 0.05
            ax.scatter([pos[f] + offset for f in d.frac], d[col], s=9, color=COLOURS[m], alpha=0.35, linewidths=0, zorder=2)
            mean = d.groupby("frac")[col].mean().reindex(fracs)
            ax.plot([pos[f] + offset for f in fracs], mean.values, color=COLOURS[m], marker=MARKERS[m], ms=5.5, lw=1.6, label=m, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xticks(range(len(fracs)))
        ax.set_xticklabels([f"{int(round(100 * f))}%" for f in fracs])
        ax.set_xlabel("share of training furnaces with wear labels", fontsize=8)
        ax.set_title(label, fontsize=9.5, loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(labelsize=8)
        if is_rate:
            ax.set_ylim(0, None)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        else:
            ax.axhline(0, color="#999999", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(outfile)
    plt.close(fig)
    print("wrote", outfile)


def main(argv):
    if "--final" in argv:
        d = pd.read_csv(os.path.join("figures", "residual_final_runs.csv"))
        d = d[d.k_failed == 0]
        names = {"fresh2": "new furnaces from the training ranges (30)", "fresh2_ood": "new furnaces with higher carbon conductivity (20)"}
        for split, name in names.items():
            panels(d[d.split == split], f"Scored once on {name}; 3 seeds per method", os.path.join("figures", f"residual_final_{split}.png"))
    else:
        d = pd.read_csv(os.path.join("figures", "residual_runs.csv"))
        panels(d[d.k_failed == 0], "Validation furnaces (30); 3 seeds per method", os.path.join("figures", "residual_val.png"))


if __name__ == "__main__":
    main(sys.argv[1:])
