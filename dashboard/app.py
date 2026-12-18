"""
Interactive dashboard for the hearth wear estimation project.

Run from the repo folder:   python -m streamlit run dashboard/app.py

Pages
  Overview          the headline numbers and what was found
  Results explorer  every score from the final evaluation, filtered by split, method and number of failed sensors
  Furnace replay    replay a simulated furnace day by day: thermocouple readings against the true wall
  Network what-if   blank thermocouples and watch the classical method and both networks react
  Simulate a furnace  your own wall: temperature profile, what moves the thermocouples, response to a hot-metal step
  Heat-conduction loss  Week 12: what a heat-equation loss can and cannot see, and whether it helped (it did not reliably)

EVERYTHING HERE IS SIMULATED. The app replays simulated histories; it is not a real-time monitor and has not been validated
on a real furnace. It needs only numpy, pandas, scipy, plotly and streamlit (no PyTorch): the networks are stored as NumPy weights
(made by dashboard/export_models.py).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "simulator"))
import hearth_simulator_v2 as sim  # noqa: E402
import hearth_transient as ht  # noqa: E402
import windows as wd  # noqa: E402

GREY, BLUE, ORANGE, INK = "#8c8c8c", "#257de0", "#f47230", "#191919"
METHODS = {"classical": ("Classical", GREY), "data-only network": ("Data-only network", BLUE),
           "physics-informed network": ("Physics-informed network", ORANGE)}
TARGET_LABELS = ["Skull", "1150 °C distance", "Wall"]
MET = ["skull_m", "skull_s", "iso_m", "iso_s", "wall_m", "wall_s", "bv_m", "bv_s", "rg_m", "rg_s"]
SPLITS = {"test": "Test furnaces (30)", "test_ood": "Out-of-distribution furnaces (20)", "val": "Validation furnaces (30)"}
LOSSES = {"data only": "#257de0", "rules": "#f47230", "residual": "#00b894", "rules + residual": "#6a4ce2"}
LOSS_SYMBOLS = {"data only": "circle", "rules": "square", "residual": "triangle-up", "rules + residual": "diamond"}
RES_SPLITS = {"fresh2": "New furnaces, training ranges (30)", "fresh2_ood": "New furnaces, higher carbon conductivity (20)",
              "test": "Earlier test furnaces (30, already seen)", "test_ood": "Earlier out-of-distribution furnaces (20, already seen)"}

st.set_page_config(page_title="Hearth wear estimation", page_icon="🔥", layout="wide")


# --------------------------------------------------------------------------- data
@st.cache_data
def load_final():
    d = pd.read_csv(os.path.join(REPO, "figures", "final_scores.csv"), header=None, skiprows=3)
    d.columns = ["split", "model", "k"] + MET
    return d


@st.cache_data
def load_per_sensor():
    return pd.read_csv(os.path.join(REPO, "figures", "final_per_sensor.csv"))


@st.cache_data
def load_four_way():
    d = pd.read_csv(os.path.join(REPO, "figures", "pinn_scores.csv"), header=None, skiprows=3)
    d.columns = ["lam_bounds", "lam_mono"] + MET
    return d


@st.cache_data
def load_identifiability():
    return pd.read_csv(os.path.join(REPO, "figures", "identifiability.csv"))


@st.cache_data
def load_residual_runs():
    return pd.read_csv(os.path.join(REPO, "figures", "residual_final_runs.csv"))


@st.cache_data
def load_residual_intervals():
    return pd.read_csv(os.path.join(REPO, "figures", "residual_final_intervals.csv"))


@st.cache_data
def load_replay():
    return pd.read_csv(os.path.join(HERE, "replay_sample.csv"))


@st.cache_resource
def load_assets():
    a = os.path.join(HERE, "assets")
    sc = np.load(os.path.join(a, "scaler.npz"))
    nets = {k: {n: np.asarray(v, float) for n, v in np.load(os.path.join(a, f"{f}.npz")).items()}
            for k, f in {"data-only network": "gru_data_only", "physics-informed network": "gru_physics"}.items()}
    return {"scaler": {"mean": sc["mean"], "std": sc["std"]}, "y_std": sc["y_std"], "nets": nets,
            "classical": json.load(open(os.path.join(a, "classical.json")))}


def banner():
    st.info("**All data on this dashboard are simulated.** It replays simulated furnace histories; it is not a real-time monitor "
            "and has not been validated on a real furnace.", icon="⚠️")


def style(fig, height=380, ytitle=None, legend_top=True, legend_y=1.02, top=30):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=top, b=10), font=dict(size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=legend_y, x=0) if legend_top else None, hovermode="x unified")
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    return fig


# --------------------------------------------------------------------------- numerical helpers
def gru_forward(w, X):
    """The GRU of simulator/train_gru.GRUNet in NumPy (verified against PyTorch by export_models.py). X: (N, L, 9) -> (N, 3)."""
    H = w["w_hh"].shape[1]
    h = np.zeros((len(X), H))
    sig = lambda a: 1.0 / (1.0 + np.exp(-a))  # noqa: E731
    for t in range(X.shape[1]):
        gi = X[:, t] @ w["w_ih"].T + w["b_ih"]
        gh = h @ w["w_hh"].T + w["b_hh"]
        r = sig(gi[:, :H] + gh[:, :H])
        z = sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * n + z * h
    return h @ w["w_out"].T + w["b_out"]


def classical_estimate(tc, c):
    """Straight-line extrapolation through TC1 and TC3 (simulator/baselines.py). tc: (N, 3). Returns (iso, wall), NaN if a sensor is out."""
    gap = np.clip(tc[:, 2] - tc[:, 0], 10.0, None)
    raw = 0.6 + (1150.0 - tc[:, 2]) * 0.4 / gap
    iso = np.polyval(c["iso_fit"], raw)
    return iso, np.polyval(c["rem_fit"], iso)


@st.cache_data
def furnace_predictions(split, scenario, failed):
    """Predictions for every window of one replay furnace with the sensors in `failed` (tuple of 0/1/2) blanked for the whole record.
    Returns a DataFrame with the end day, the true labels and the change/absolute predictions of the three methods."""
    f = load_replay()
    f = f[(f.split == split) & (f.scenario == scenario)].sort_values("day").reset_index(drop=True)
    A = load_assets()
    X, y, y_abs, days = wd.furnace_windows(f, 60, 5)                 # raw windows, NaN where a sensor was out
    y0 = y_abs - y
    # networks: scale, then blank the failed sensors exactly as in training (value 0 after scaling, missing flag 1)
    Z = wd.apply_scaler(X, A["scaler"])
    m = np.zeros(3)
    m[list(failed)] = 1.0
    Z[:, :, 0:3] *= 1 - m
    Z[:, :, 3:6] *= 1 - m
    Z[:, :, 6:9] = np.maximum(Z[:, :, 6:9], m)
    out = {"day": days, "true_skull": y_abs[:, 0], "true_iso": y_abs[:, 1], "true_wall": y_abs[:, 2]}
    for key, w in A["nets"].items():
        ch = gru_forward(w, Z) * A["y_std"]                            # change since day 0 (m)
        for i, t in enumerate(["skull", "iso", "wall"]):
            out[f"{key}|{t}"] = y0[:, i] + ch[:, i]
    # classical: fill outages up to 5 days, blank failed sensors today, compare with the furnace's own reference
    tc = f[["TC1", "TC2", "TC3"]].ffill(limit=5).to_numpy(float)
    now = tc[days].copy()
    now[:, list(failed)] = np.nan
    with np.errstate(all="ignore"):
        ref = np.array([np.nanmedian(c) if np.isfinite(c).any() else np.nan for c in tc[:wd.REF_DAYS].T])
    iso_n, wall_n = classical_estimate(now, A["classical"])
    iso_r, wall_r = classical_estimate(ref[None, :], A["classical"])
    d_iso = np.where(np.isfinite(iso_n - iso_r[0]), iso_n - iso_r[0], 0.0)
    d_wall = np.where(np.isfinite(wall_n - wall_r[0]), wall_n - wall_r[0], 0.0)
    out["classical|skull"] = y0[:, 0]                                   # the classical skull change is always zero
    out["classical|iso"] = y0[:, 1] + d_iso
    out["classical|wall"] = y0[:, 2] + d_wall
    return pd.DataFrame(out)


def impossible(skull, iso, wall, tol=0.01):
    """The study's definition: a negative thickness or an isotherm beyond wall + skull (more than 1 cm)."""
    return (skull < -tol) | (iso < -tol) | (wall < -tol) | (iso - wall - skull > tol)


# --------------------------------------------------------------------------- page: overview
def page_overview():
    st.title("Hearth wear and skull estimation under thermocouple failure")
    st.caption("Physics-informed deep learning for blast furnace hearths: a simulation study")
    banner()
    d = load_final()
    t = d[(d.split == "test") & (d.k == 0)].set_index("model")
    o = d[(d.split == "test_ood") & (d.k == 0)].set_index("model")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Skull change, R² (test furnaces)", f"{t.loc['physics-informed network', 'skull_m']:.2f}",
              help="Both networks estimate the skull well. The classical method scores below zero.")
    c2.metric("Wall change, R² (test furnaces)", f"{t.loc['physics-informed network', 'wall_m']:.2f}",
              f"{t.loc['physics-informed network', 'wall_m'] - t.loc['data-only network', 'wall_m']:+.2f} vs data-only",
              help="The wall is the hardest target: three thermocouples cannot separate the layers.")
    c3.metric("Impossible predictions (test)", f"{t.loc['physics-informed network', 'bv_m'] * 100:.0f}%",
              f"{(t.loc['physics-informed network', 'bv_m'] - t.loc['data-only network', 'bv_m']) * 100:+.0f} points vs data-only", delta_color="inverse",
              help="Share of windows with a negative thickness or an isotherm beyond wall plus skull.")
    c4.metric("Wall R², out of distribution", f"{o.loc['physics-informed network', 'wall_m']:.2f}",
              f"{o.loc['physics-informed network', 'wall_m'] - o.loc['data-only network', 'wall_m']:+.2f} vs data-only",
              help="Carbon conductivity above anything seen in training. Consistent, not proven (3 seeds).")
    st.subheader("What was found")
    st.markdown(
        "- **Neural networks beat the classical method** on every target, on test and out-of-distribution furnaces.\n"
        "- **The skull can be estimated; the wall and the 1150 °C isotherm are hard** (R² 0.2 to 0.4).\n"
        "- **The physics terms remove most impossible predictions** (a negative skull, an isotherm outside the solid, a wall that grows back) at no cost in accuracy. "
        "A follow-up found that simply clipping the outputs removes all impossible values.\n"
        "- **Follow-up on new furnaces:** inside the training ranges the network is not shown to beat boosted trees given the elapsed days.\n"
        "- **A loss built on the heat equation did not reliably help** (Week 12): it only rules out errors of about 20 cm, not the 10 cm that matter for the wall. "
        "See the *Heat-conduction loss* page.\n"
        "- **They did not make the network more robust to thermocouple failure**: the three sensors are largely redundant, and TC3 alone is as informative as all three.")
    st.subheader("Hypotheses")
    st.dataframe(pd.DataFrame({
        "": ["H1", "H2", "H3"],
        "Hypothesis": ["A neural network estimates wear better than the classical extrapolation.",
                       "The physics-informed network has lower error than the data-only network on unseen furnaces.",
                       "With 1 or 2 thermocouples failed, the physics-informed network loses less accuracy."],
        "Outcome": ["Supported", "Not clearly supported (follow-up: only out of distribution)", "Not supported"]}), hide_index=True, width="stretch")
    st.subheader("How to use this dashboard")
    st.markdown("Pick a page in the sidebar. **Results explorer** shows every score. **Furnace replay** and **Network what-if** replay furnaces the "
                "networks never saw. **Simulate a furnace** lets you build your own wall and see what moves the thermocouples.")
    st.subheader("Known limits and next steps")
    st.dataframe(pd.DataFrame({
        "Limit": ["Weak wall estimate (R² about 0.34 on the one-shot test)",
                  "Simplified physics (steady 1D heat flow, skull capped at 300 mm)",
                  "No real furnace data; one simulator written by the same author",
                  "Three thermocouples carry little information about the wall"],
        "Planned check": ["Test a fourth thermocouple closer to the hot face or in the ceramic; predict total thermal resistance, which the sensors can see.",
                          "Vary or remove the skull cap, add end-of-life furnaces, run sensitivity tests on the assumed values.",
                          "Compare with published hearth temperature data; ask a refractory or ironmaking engineer to review the physics.",
                          "Sensor-layout study (where a fourth sensor adds most)."],
        "Status": ["Open", "Open", "Open (partial comparison in the repository)", "Open"]}), hide_index=True, width="stretch")
    st.subheader("About and reproducing")
    st.markdown("Built by a second-year ceramic engineering student with help from Claude (Anthropic), which wrote most of the code and first drafts; "
                "the topic, scope and the claims are the student's responsibility. All data are simulated. "
                "To check the headline numbers: `pip install -r requirements.txt`, then `python reproduce.py`. Tests run on every push.")


# --------------------------------------------------------------------------- page: results explorer
def page_results():
    st.title("Results explorer")
    banner()
    d = load_final()
    c1, c2 = st.columns([2, 1])
    split = c1.radio("Furnaces", list(SPLITS), format_func=SPLITS.get, horizontal=True)
    k = c2.slider("Thermocouples failed (of 3)", 0, 2, 0, help="The sensors are blanked for the whole window; scores are averaged over which sensors fail.")
    v = d[(d.split == split) & (d.k == k)]
    st.caption("Mean of 3 random seeds for the networks; error bars show the standard deviation across seeds. The classical method is deterministic.")

    left, right = st.columns(2)
    with left:
        st.subheader("Accuracy (R² of the change since day 0)")
        fig = go.Figure()
        for m, (lab, col) in METHODS.items():
            r = v[v.model == m].iloc[0]
            ys = [r.skull_m, r.iso_m, r.wall_m]
            es = [0 if pd.isna(e) else e for e in (r.skull_s, r.iso_s, r.wall_s)]
            fig.add_bar(name=lab, x=TARGET_LABELS, y=ys, marker_color=col, error_y=dict(type="data", array=es, color="#333"),
                        text=[f"{y:.2f}" for y in ys], textposition="outside", cliponaxis=False)
        fig.add_hline(y=0, line_color="#7a7a7a", line_width=1)
        fig.update_layout(barmode="group")
        st.plotly_chart(style(fig, 400, "R²"), width="stretch")
        st.caption("Below zero means worse than predicting no change.")
    with right:
        st.subheader("Physical plausibility")
        fig = go.Figure()
        for m, (lab, col) in METHODS.items():
            r = v[v.model == m].iloc[0]
            ys = [r.bv_m * 100, r.rg_m * 100]
            fig.add_bar(name=lab, x=["Impossible predictions", "Wall regrowth"], y=ys, marker_color=col,
                        text=[f"{y:.0f}%" for y in ys], textposition="outside", cliponaxis=False)
        fig.update_layout(barmode="group")
        st.plotly_chart(style(fig, 400, "% of windows / window pairs"), width="stretch")
        st.caption("Lower is better. Impossible: a negative thickness or an isotherm beyond wall plus skull. Regrowth: the wall appears to grow back by more than 2 cm.")

    st.subheader("Accuracy against the number of failed thermocouples")
    tsel = st.radio("Target", TARGET_LABELS, index=2, horizontal=True)
    col = {"Skull": "skull", "1150 °C distance": "iso", "Wall": "wall"}[tsel]
    fig = go.Figure()
    for m, (lab, colr) in METHODS.items():
        r = d[(d.split == split) & (d.model == m) & (d.k <= 2)].sort_values("k")
        fig.add_scatter(name=lab, x=r.k, y=r[col + "_m"], mode="lines+markers", line=dict(color=colr, width=2.5), marker=dict(size=8),
                        error_y=dict(type="data", array=r[col + "_s"].fillna(0), color=colr, thickness=1.2))
    fig.update_xaxes(title_text="thermocouples failed (of 3)", tickvals=[0, 1, 2])
    st.plotly_chart(style(fig, 360, "R²"), width="stretch")

    st.subheader("Which sensors carry the information?")
    ps = load_per_sensor()
    ps = ps[ps.split == split]
    groups = [("All three", None), ("TC3 only", "TC1+TC2"), ("TC2 only", "TC1+TC3"), ("TC1 only", "TC2+TC3")]
    fig = go.Figure()
    for m in ["data-only network", "physics-informed network"]:
        lab, colr = METHODS[m]
        ys = []
        for g, lost in groups:
            if lost is None:
                ys.append(float(d[(d.split == split) & (d.model == m) & (d.k == 0)][col + "_m"].iloc[0]))
            else:
                ys.append(float(ps[(ps.model == m) & (ps.combo_name == lost)][col].iloc[0]))
        fig.add_bar(name=lab, x=[g[0] for g in groups], y=ys, marker_color=colr, text=[f"{y:.2f}" for y in ys], textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group")
    st.plotly_chart(style(fig, 360, f"R² ({tsel.lower()} change), only these sensors working"), width="stretch")
    st.caption("TC3 (deepest, nearest the hot face) alone matches all three; TC1 alone is clearly weakest. The sensors are largely redundant.")

    with st.expander("Four-way comparison of the physics terms (validation furnaces, no sensor masking in training)"):
        f4 = load_four_way()
        names = {(0.0, 0.0): "Data only", (0.0, 1.0): "No-regrowth term only", (1.0, 0.0): "Bounds term only", (1.0, 1.0): "Both terms"}
        tab = pd.DataFrame({"Setting": [names[(a, b)] for a, b in zip(f4.lam_bounds, f4.lam_mono)],
                            "Skull R²": f4.skull_m.round(3), "1150 °C R²": f4.iso_m.round(3), "Wall R²": f4.wall_m.round(3),
                            "Impossible predictions": (f4.bv_m * 100).round(1).astype(str) + "%", "Wall regrowth": (f4.rg_m * 100).round(1).astype(str) + "%"})
        st.dataframe(tab, hide_index=True, width="stretch")
    with st.expander("All numbers for this selection"):
        show = v.assign(method=v.model.map(lambda m: METHODS[m][0]))[["method", "skull_m", "skull_s", "iso_m", "iso_s", "wall_m", "wall_s", "bv_m", "rg_m"]]
        show.columns = ["Method", "Skull R²", "± sd", "1150 °C R²", "± sd ", "Wall R²", "± sd  ", "Impossible", "Regrowth"]
        st.dataframe(show.round(3), hide_index=True, width="stretch")
        st.download_button("Download all final scores (CSV)", d.to_csv(index=False), "final_scores_tidy.csv", "text/csv")


# --------------------------------------------------------------------------- furnace picker shared by two pages
def pick_furnace(key):
    f = load_replay()
    d0 = f[f.day == 0].sort_values(["split", "scenario"])
    names = {}
    for _, r in d0.iterrows():
        kind = "Test" if r.split == "test" else "Out-of-distribution"
        names[(r.split, int(r.scenario))] = f"{kind} furnace {int(r.scenario)}  (starting wall {r.remaining_m:.2f} m)"
    sel = st.selectbox("Furnace", list(names), format_func=names.get, key=key)
    return sel, f[(f.split == sel[0]) & (f.scenario == sel[1])].sort_values("day").reset_index(drop=True)


# --------------------------------------------------------------------------- page: furnace replay
def page_replay():
    st.title("Furnace replay")
    banner()
    st.caption("A simulated furnace that none of the networks saw in training. Thermocouple readings (top) and the true state of the wall (bottom).")
    (split, sid), f = pick_furnace("replay_furnace")
    c1, c2 = st.columns([3, 1])
    day = c1.slider("Day", 0, int(f.day.max()), int(f.day.max()) // 2)
    shown = c2.multiselect("Sensors shown", ["TC1", "TC2", "TC3"], default=["TC1", "TC2", "TC3"])
    mode = st.radio("Bottom chart shows", ["Change since day 0 (cm)", "Absolute (m)"], horizontal=True)
    cols = {"TC1": "#7f7f7f", "TC2": "#17a398", "TC3": "#6f4aa8"}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.5, 0.5],
                        subplot_titles=("Thermocouple readings (°C); gaps are sensor outages",
                                        "True state of the wall: " + ("change since day 0 (cm)" if mode.startswith("Change") else "absolute (m)")))
    for tc in shown:
        fig.add_scatter(x=f.day, y=f[tc], name=tc, mode="lines", line=dict(color=cols[tc], width=1.6), connectgaps=False, row=1, col=1)
    out = f[f[["TC1", "TC2", "TC3"]].isna().any(axis=1)]
    if len(out):
        fig.add_scatter(x=out.day, y=[f[["TC1", "TC2", "TC3"]].min().min() - 8] * len(out), mode="markers", name="outage day (any sensor)",
                        marker=dict(symbol="line-ns", size=9, color="#d62728", line=dict(width=1.5, color="#d62728")), row=1, col=1)
    for col, lab, colr in [("remaining_m", "Remaining wall", INK), ("iso1150_m", "1150 °C distance", "#c0504d"), ("skull_m", "Skull", BLUE)]:
        y = (f[col] - f[col].iloc[0]) * 100 if mode.startswith("Change") else f[col]
        fig.add_scatter(x=f.day, y=y, name=lab, mode="lines", line=dict(color=colr, width=2.2), row=2, col=1)
    fig.add_vline(x=day, line_dash="dash", line_color="#444", line_width=1.2)
    fig.update_xaxes(title_text="day", row=2, col=1)
    st.plotly_chart(style(fig, 660, legend_y=1.1, top=90), width="stretch")
    r = f[f.day == day].iloc[0]
    m = st.columns(6)
    m[0].metric("Day", day)
    m[1].metric("Remaining wall", f"{r.remaining_m:.3f} m", f"{r.remaining_m - f.remaining_m.iloc[0]:+.3f} m since day 0", delta_color="off")
    m[2].metric("1150 °C distance", f"{r.iso1150_m:.3f} m", f"{r.iso1150_m - f.iso1150_m.iloc[0]:+.3f} m", delta_color="off")
    m[3].metric("Skull", f"{r.skull_m:.3f} m", f"{r.skull_m - f.skull_m.iloc[0]:+.3f} m", delta_color="off")
    m[4].metric("Hot-metal temperature", f"{r.T_hotmetal:.0f} °C")
    n_out = int(f[f.day <= day][["TC1", "TC2", "TC3"]].isna().any(axis=1).sum())
    m[5].metric("Outage days so far", n_out)
    st.caption("Notice how the skull moves the readings much more than the slow wear of the wall does. This is why the wall is hard to estimate.")


# --------------------------------------------------------------------------- page: network what-if
def page_whatif():
    st.title("Network what-if")
    banner()
    st.caption("Blank thermocouples and see how the classical method and the two networks react. The furnace is one the networks never saw. "
               "Each method is told the starting state (as in the study), and estimates the change from there.")
    (split, sid), f = pick_furnace("whatif_furnace")
    c1, c2, c3 = st.columns([1.3, 1.6, 1.3])
    failed_names = c1.multiselect("Failed thermocouples", ["TC1", "TC2", "TC3"], help="Blanked for the whole record.")
    failed = tuple(sorted(["TC1", "TC2", "TC3"].index(x) for x in failed_names))
    shown = c2.multiselect("Methods shown", list(METHODS), default=list(METHODS), format_func=lambda m: METHODS[m][0])
    mode = c3.radio("Show", ["Absolute (m)", "Change since day 0 (m)"], horizontal=True)
    tsel = st.radio("Target", TARGET_LABELS, index=2, horizontal=True)
    ti = TARGET_LABELS.index(tsel)
    tkey = ["skull", "iso", "wall"][ti]
    P = furnace_predictions(split, sid, failed)
    last = int(P.day.max())
    cutoff = st.slider("Replay up to day", int(P.day.min()), last, last, help="Drag to replay the furnace: predictions are drawn only up to this day.")
    base = 0.0 if mode.startswith("Abs") else P[f"true_{tkey}"].iloc[0]

    fig = go.Figure()
    fig.add_scatter(x=P.day, y=P[f"true_{tkey}"] - base, name="True value", mode="lines", line=dict(color=INK, width=3))
    Pc = P[P.day <= cutoff]
    for m in shown:
        lab, colr = METHODS[m]
        fig.add_scatter(x=Pc.day, y=Pc[f"{m}|{tkey}"] - base, name=lab, mode="lines", line=dict(color=colr, width=2, dash="dot" if m == "classical" else "solid"))
    fig.add_vline(x=cutoff, line_dash="dash", line_color="#444", line_width=1.2)
    fig.update_xaxes(title_text="day")
    st.plotly_chart(style(fig, 420, f"{tsel} ({'m' if mode.startswith('Abs') else 'change, m'})"), width="stretch")

    st.subheader("Accuracy on this furnace, up to the chosen day")
    rows = []
    for m in METHODS:
        lab, _ = METHODS[m]
        sub = P[P.day <= cutoff]
        err = {t: np.sqrt(np.mean((sub[f"{m}|{t}"] - sub[f"true_{t}"]) ** 2)) * 100 for t in ["skull", "iso", "wall"]}
        bad = impossible(sub[f"{m}|skull"], sub[f"{m}|iso"], sub[f"{m}|wall"]).mean() * 100
        rows.append({"Method": lab, "Skull error (cm)": round(err["skull"], 1), "1150 °C error (cm)": round(err["iso"], 1),
                     "Wall error (cm)": round(err["wall"], 1), "Impossible predictions": f"{bad:.0f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Root-mean-square error on this one furnace. One furnace is a small sample: the study's scores (Results explorer) average over 30 test furnaces and 3 seeds. "
               "The dashboard networks are a single-seed demonstration trained as in the study.")


# --------------------------------------------------------------------------- page: simulate a furnace
DEFAULTS = dict(carb=1.2, cer=0.30, skull=0.10, k_c=20.0, k_cer=5.0, r_back=0.014, T_hm=1480.0, h=25.0, T_w=40.0)
PRESETS = {
    "Typical hearth": DEFAULTS,
    "Ceramic worn away": dict(DEFAULTS, cer=0.0, carb=1.3),
    "Thick skull, stagnant flow": dict(DEFAULTS, skull=0.25, h=18.0),
    "Active flow, skull melted": dict(DEFAULTS, skull=0.0, h=50.0),
    "High-conductivity carbon (beyond the training range)": dict(DEFAULTS, k_c=40.0),
}


def apply_preset():
    st.session_state.update(PRESETS[st.session_state["preset"]])


def sim_params():
    s = st.session_state
    return dict(carb=float(s.carb), cer=float(s.cer), skull=float(s.skull), k_c=float(s.k_c), k_cer=float(s.k_cer), k_s=sim.K_S_NOM,
                r_back=float(s.r_back), T_hm=float(s.T_hm), h=float(s.h), T_w=float(s.T_w))


def solve(p):
    dx, k, rcp = ht.build_grid(p["carb"], p["cer"], p["skull"], p["k_c"], p["k_cer"], p["k_s"])
    T0 = np.full(len(dx), 0.5 * (p["T_w"] + p["T_hm"]))
    T, q_out, q_in = ht.implicit_step(T0, dx, k, rcp, p["T_w"], p["T_hm"], p["h"], np.inf, p["r_back"])
    return dx, k, rcp, T, q_out, q_in


@st.cache_data
def steady(**p):
    dx, k, rcp, T, q_out, q_in = solve(p)
    xs = np.concatenate([[0.0], np.cumsum(dx) - dx / 2, [dx.sum()]])
    Ts = np.concatenate([[p["T_w"] + q_out * p["r_back"]], T, [p["T_hm"] - q_in / p["h"]]])
    return dict(xs=xs, Ts=Ts, tc=ht.thermocouples(T, dx), q=q_out,
                iso=ht.isotherm_from_profile(T, dx, p["T_w"], p["T_hm"], p["h"], q_out, q_in, p["r_back"]), total=float(dx.sum()))


@st.cache_data
def step_response(step, days=40, **p):
    dx, k, rcp, T, _, _ = solve(p)
    start = ht.thermocouples(T, dx)
    series = [start.copy()]
    for _ in range(days):
        for _ in range(ht.SUBSTEPS):
            T, _, _ = ht.implicit_step(T, dx, k, rcp, p["T_w"], p["T_hm"] + step, p["h"], ht.DT, p["r_back"])
        series.append(ht.thermocouples(T, dx))
    final = ht.thermocouples(ht.implicit_step(np.full(len(dx), 0.5 * (p["T_w"] + p["T_hm"] + step)), dx, k, rcp, p["T_w"], p["T_hm"] + step, p["h"], np.inf, p["r_back"])[0], dx)
    return np.array(series) - start, final - start


def page_simulate():
    st.title("Simulate a furnace")
    banner()
    st.caption("Build your own hearth wall with the project's heat-transfer model and see what the thermocouples read. "
               "Ceramic conductivity, film coefficient and skull conductivity are assumptions of the study; see the report.")
    for k_, v_ in DEFAULTS.items():
        st.session_state.setdefault(k_, v_)
    ctl, out = st.columns([1, 2.4], gap="large")
    with ctl:
        st.selectbox("Preset", list(PRESETS), key="preset", on_change=apply_preset)
        st.slider("Carbon thickness (m)", 0.7, 1.9, key="carb", step=0.05)
        st.slider("Ceramic thickness (m)", 0.0, 0.5, key="cer", step=0.01)
        st.slider("Skull thickness (m)", 0.0, 0.30, key="skull", step=0.01)
        st.slider("Carbon conductivity (W/m·K)", 10.0, 45.0, key="k_c", step=1.0, help="The study trained on 13 to 35; 38 to 45 was the out-of-distribution test.")
        st.slider("Ceramic conductivity (W/m·K)", 3.0, 7.0, key="k_cer", step=0.5)
        st.slider("Backing thermal resistance (m²K/W)", 0.005, 0.025, key="r_back", step=0.0005, format="%.4f")
        st.slider("Hot-metal temperature (°C)", 1400.0, 1600.0, key="T_hm", step=5.0)
        st.slider("Hot-side film coefficient (W/m²K)", 10.0, 60.0, key="h", step=1.0)
        st.slider("Cooling-water temperature (°C)", 20.0, 60.0, key="T_w", step=1.0)
    p = sim_params()
    S = steady(**p)
    with out:
        m = st.columns(5)
        m[0].metric("Heat flux (kW/m²)", f"{S['q'] / 1000:.1f}")
        for i in range(3):
            m[1 + i].metric(f"TC{i + 1} ({sim.TC_POS[i]:.1f} m)", f"{S['tc'][i]:.0f} °C")
        m[4].metric("1150 °C isotherm", f"{S['iso']:.2f} m", help="Distance from the carbon cold face.")

        st.subheader("Temperature through the wall")
        fig = go.Figure()
        edges = [(0, p["carb"], "#d6d6d6", "Carbon"), (p["carb"], p["carb"] + p["cer"], "#e9e4da", "Ceramic"), (p["carb"] + p["cer"], S["total"], "#dfe9f7", "Skull")]
        for a, b, colr, lab in edges:
            if b - a > 1e-3:
                fig.add_vrect(x0=a, x1=b, fillcolor=colr, opacity=0.65, line_width=0, layer="below", annotation_text=lab, annotation_position="top left")
        fig.add_scatter(x=S["xs"], y=S["Ts"], mode="lines", name="Temperature", line=dict(color=INK, width=3))
        fig.add_scatter(x=list(sim.TC_POS), y=list(S["tc"]), mode="markers+text", name="Thermocouples", text=["TC1", "TC2", "TC3"], textposition="bottom right",
                        marker=dict(color=BLUE, size=11, line=dict(color="white", width=1)))
        fig.add_hline(y=sim.T_SOL, line_dash="dash", line_color="#c0504d", annotation_text="1150 °C", annotation_position="bottom right")
        if 0 < S["iso"] < S["total"]:
            fig.add_vline(x=S["iso"], line_dash="dot", line_color="#c0504d")
        fig.update_xaxes(title_text="distance from the carbon cold face (m)")
        st.plotly_chart(style(fig, 380, "°C", legend_top=True), width="stretch")

        st.subheader("What moves the TC3 reading?")
        base = S["tc"][2]
        cer_w = min(0.10, p["cer"])
        cases = [(f"Ceramic wear ({cer_w * 1000:.0f} mm)", dict(cer=p["cer"] - cer_w), True),
                 ("Carbon wear (100 mm)", dict(carb=max(p["carb"] - 0.10, 0.62)), True),
                 ("Skull melts away", dict(skull=0.0), False), ("Skull grows by 50 mm", dict(skull=min(p["skull"] + 0.05, 0.30)), False),
                 ("Carbon conductivity +20%", dict(k_c=p["k_c"] * 1.2), False), ("Backing resistance +20%", dict(r_back=p["r_back"] * 1.2), False),
                 ("Hot-metal temperature +20 °C", dict(T_hm=p["T_hm"] + 20), False), ("Film coefficient +20%", dict(h=p["h"] * 1.2), False)]
        rows = [(lab, steady(**dict(p, **chg))["tc"][2] - base, wear) for lab, chg, wear in cases]
        rows.sort(key=lambda r: abs(r[1]))
        fig = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h", marker_color=[BLUE if r[2] else GREY for r in rows],
                               text=[f"{r[1]:+.0f} °C" for r in rows], textposition="outside", cliponaxis=False))
        fig.add_vrect(x0=-1.5, x1=1.5, fillcolor=ORANGE, opacity=0.35, line_width=0, layer="below")
        vals = [r[1] for r in rows]
        fig.update_xaxes(title_text="change in the TC3 reading (°C)", range=[min(0, min(vals)) * 1.8 - 5, max(0, max(vals)) * 1.25 + 5])
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 360, legend_top=False), width="stretch")
        st.caption("Blue = wear, grey = everything else, orange band = sensor noise (±1.5 °C). Wear moves the reading far less than the other factors do. "
                   "This is the identifiability problem behind the study: a change in the readings can have many causes besides wear.")

        st.subheader("Response to a step in hot-metal temperature")
        step = st.slider("Step in hot-metal temperature (°C)", -100, 100, 50, step=10)
        if step != 0:
            ser, final = step_response(step, **p)
            fig = go.Figure()
            for i, colr in enumerate(["#7f7f7f", "#17a398", "#6f4aa8"]):
                fig.add_scatter(x=np.arange(len(ser)), y=ser[:, i], name=f"TC{i + 1}", mode="lines", line=dict(color=colr, width=2.2))
            fig.update_xaxes(title_text="days after the step")
            st.plotly_chart(style(fig, 320, "change in reading (°C)"), width="stretch")
            reach = np.flatnonzero(ser[:, 2] >= 0.632 * final[2]) if step > 0 else np.flatnonzero(ser[:, 2] <= 0.632 * final[2])
            st.caption(f"TC3 covers 63% of its final change ({final[2]:+.0f} °C) after about {reach[0] if len(reach) else 'more than 40'} days: "
                       "readings lag the furnace's conditions, and thicker walls lag more.")
        else:
            st.caption("Move the slider away from zero to see the thermocouples respond.")


# --------------------------------------------------------------------------- page: heat-conduction loss
def page_residual():
    st.title("Does a heat-conduction loss help?")
    st.caption("Week 12: a loss built on the heat equation, tested with and without wear labels")
    banner()
    st.markdown(
        "The first physics-informed network only knew two rules (no negative thickness, the wall cannot grow back). This test adds the **heat equation** itself. "
        "The network proposes the skull, wall and 1150 °C distance, plus the material values the thermocouples do not give (within their literature ranges). "
        "A steady heat-conduction model turns them into thermocouple readings, and the loss is the mismatch. "
        "Because it needs no wear labels, it could in principle help when labels are rare, so each loss was also trained with only 25% or 10% of the furnaces labelled.")

    st.subheader("1. What the heat equation can and cannot see")
    ident = load_identifiability()
    ident = ident[ident.n >= 10]
    base = ident[ident.kind == "none"].iloc[0]
    names = {"skull": "Skull", "wall": "Remaining wall", "iso": "1150 °C distance"}
    cols = {"skull": ORANGE, "wall": BLUE, "iso": GREY}
    show = st.multiselect("Quantity with a wrong proposed value", list(names), default=list(names), format_func=names.get)
    fig = go.Figure()
    for kind in show:
        t = pd.concat([ident[ident.kind == kind], pd.DataFrame([base]).assign(error=0.0)]).sort_values("error")
        fig.add_scatter(name=names[kind], x=t.error * 100, y=t.share_unseen * 100, mode="lines+markers", line=dict(color=cols[kind], width=2.5),
                        marker=dict(size=8), hovertemplate="error %{x:+.0f} cm: unseen in %{y:.0f}% of windows")
    fig.update_xaxes(title_text="error in the proposed value (cm)")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(style(fig, 360, "windows where the loss cannot see the error (%)"), width="stretch")
    st.caption("100 validation windows. For each wrong proposal the material values were chosen to make the loss as small as possible. If it can still be near zero, "
               "the loss cannot correct that error. Errors of 10 cm or less are mostly invisible; errors of about 20 cm are seen. "
               "A 10 cm wall change moves the total thermal resistance by only 2 to 10%, which is why the wall is hard. "
               "Errors in the other direction (a negative wall change, say) mostly make the proposal impossible, which the bounds rule already catches.")

    st.subheader("2. Did it help? Scored once on 50 new furnaces")
    runs = load_residual_runs()
    c1, c2, c3 = st.columns([2, 1, 1])
    split = c1.radio("Furnaces", list(RES_SPLITS), format_func=RES_SPLITS.get, key="res_split")
    k = c2.slider("Thermocouples failed", 0, 2, 0, key="res_k")
    what = c3.radio("Score", ["1150 °C distance R²", "Wall R²", "Skull R²", "Impossible predictions"], key="res_what")
    col = {"1150 °C distance R²": "iso", "Wall R²": "wall", "Skull R²": "skull", "Impossible predictions": "bounds_violation"}[what]
    v = runs[(runs.split == split) & (runs.k_failed == k)]
    fracs = sorted(v.frac.unique(), reverse=True)
    xs = [f"{int(round(f * 100))}% labelled" for f in fracs]
    fig = go.Figure()
    for m, colr in LOSSES.items():
        d = v[v.method == m]
        mean = d.groupby("frac")[col].mean().reindex(fracs)
        mult = 100 if col == "bounds_violation" else 1
        for f in fracs:
            pts = d[d.frac == f][col] * mult
            fig.add_scatter(x=[f"{int(round(f * 100))}% labelled"] * len(pts), y=pts, mode="markers", marker=dict(color=colr, size=6, opacity=0.35),
                            showlegend=False, hoverinfo="skip")
        fig.add_scatter(name=m, x=xs, y=mean.values * mult, mode="lines+markers", line=dict(color=colr, width=2.5),
                        marker=dict(size=9, symbol=LOSS_SYMBOLS[m]), hovertemplate="%{y:.2f}")
    if col != "bounds_violation":
        fig.add_hline(y=0, line_color="#7a7a7a", line_width=1)
    st.plotly_chart(style(fig, 400, "% of windows" if col == "bounds_violation" else "R² of the change since day 0"), width="stretch")
    st.caption("Lines are the mean of 3 seeds, dots are single seeds. With few labels the scores depend mostly on which furnaces happen to be labelled, so the seeds scatter widely.")

    iv = load_residual_intervals()
    iv = iv[iv.split == split]
    if len(iv):
        st.markdown("**Rules + residual minus rules** (average of 3 seeds, 95% interval from resampling furnaces). An interval that includes zero means no reliable difference.")
        tab = iv.assign(**{"labels": (iv.frac * 100).round().astype(int).astype(str) + "%", "target": iv.target.map({"skull": "Skull", "iso": "1150 °C", "wall": "Wall"}),
                           "difference": iv.r2_a_minus_b.map("{:+.3f}".format), "95% interval": [f"({a:+.3f}, {b:+.3f})" for a, b in zip(iv.low95, iv.high95)],
                           "excludes zero": ((iv.low95 > 0) | (iv.high95 < 0)).map({True: "yes", False: "no"})})[
            ["labels", "target", "difference", "95% interval", "excludes zero"]]
        st.dataframe(tab, hide_index=True, width="stretch")

    st.subheader("What this shows")
    st.markdown(
        "- **No reliable accuracy gain.** With all labels the residual moved the 1150 °C and wall scores by +0.02 to +0.03, and the intervals include zero. "
        "Out of 18 comparisons on the new furnaces, 4 excluded zero and they point both ways.\n"
        "- **The one big gain is not trusted.** High-conductivity furnaces with 25% labels improved by about +0.2, but every model scored below zero there and it did not repeat at 10% or 100% labels.\n"
        "- **Rules, not the residual, remove impossible predictions.** The residual alone does not (32 to 64%).\n"
        "- **Why:** the thermocouples carry too little information about the wall for any loss to recover it. Better sensing (a thermocouple in the ceramic or nearer the hot face) would help more than a better loss.")
    st.caption("Everything is simulated. Details: docs/findings_residual.md in the repository.")


# --------------------------------------------------------------------------- main
PAGES = {"Overview": page_overview, "Results explorer": page_results, "Furnace replay": page_replay,
         "Network what-if": page_whatif, "Simulate a furnace": page_simulate,
         "Heat-conduction loss": page_residual}
with st.sidebar:
    st.header("🔥 Hearth wear")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Simulation study. Not validated on a real furnace.\n\nCode and report: github.com/abhineet-06-mahapatra/hearth-pinn-wear-estimation")
PAGES[page]()
