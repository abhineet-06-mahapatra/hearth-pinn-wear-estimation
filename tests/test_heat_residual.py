"""
Tests for simulator/heat_residual.py and simulator/residual_experiment.py (Week 12).
Run:  python -m pytest tests/test_heat_residual.py -v
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator"))
import heat_residual as hr  # noqa: E402
import hearth_simulator_v2 as sim  # noqa: E402
import residual_experiment as rx  # noqa: E402
import windows as wd  # noqa: E402

D = torch.float64


def tens(*vals):
    return [torch.tensor([v], dtype=D) for v in vals]


def raw_from(values):
    """Inverse of latents_from_raw: the raw network outputs that give these physical values."""
    raw = []
    for name in hr.LATENTS:
        lo, hi = hr.RANGES[name]
        v = values[name]
        u = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if name == "h" else (v - lo) / (hi - lo)
        u = float(np.clip(u, 1e-6, 1 - 1e-6))
        raw.append(np.log(u / (1 - u)))
    return torch.tensor([raw], dtype=D)


TRUE = dict(k_c=24.0, k_cer=5.0, k_s=2.0, r_back=0.0142, h=28.0, c=0.35)


def furnace(skull=0.08, carbon=1.4, cer=0.35, p=TRUE):
    """Readings and isotherm of one wall from the project's own steady simulator (hearth_simulator_v2)."""
    r_rest = cer / p["k_cer"] + carbon / p["k_c"] + p["r_back"]
    q = sim.heat_flux(hr.T_HM, hr.T_W, p["h"], skull, p["k_s"], r_rest)
    tc = sim.tc_temps(hr.T_W, q, p["k_c"], p["r_back"])
    iso = sim.isotherm_distance(hr.T_W, q, p["k_c"], carbon, p["k_cer"], cer, skull, p["k_s"], r_back=p["r_back"])
    return tc, iso, skull, carbon + cer


def test_forward_model_matches_the_project_simulator():
    for skull, carbon, cer in [(0.0, 1.4, 0.35), (0.08, 1.4, 0.35), (0.20, 1.0, 0.0), (0.05, 0.8, 0.45)]:
        p = dict(TRUE, c=cer)
        tc, iso, s, w = furnace(skull, carbon, cer, p)
        lat = {k: torch.tensor([v], dtype=D) for k, v in p.items() if k != "c"}
        model = hr.thermocouple_model(*tens(s, cer, carbon), lat).numpy()[0]
        assert np.allclose(model, tc, atol=1e-6)
        t_iso = hr.temperature_at(torch.tensor([iso], dtype=D), *tens(s, cer, carbon), lat).item()
        assert t_iso == pytest.approx(sim.T_SOL, abs=1e-5) or iso >= s + cer + carbon - 1e-6


def test_residual_is_zero_at_the_truth():
    tc, iso, s, w = furnace()
    tc_res, iso_res = hr.residuals(*tens(s, iso, w), raw_from(TRUE), torch.as_tensor(np.array([tc]), dtype=D), torch.zeros(1, 3, dtype=D))
    assert torch.allclose(tc_res, torch.zeros_like(tc_res), atol=1e-4)
    assert abs(iso_res.item()) < 1e-3
    assert hr.residual_loss(*tens(s, iso, w), raw_from(TRUE), torch.as_tensor(np.array([tc]), dtype=D), torch.zeros(1, 3, dtype=D)).item() < 1e-6


def test_wrong_ceramic_thickness_with_wrong_parameters_costs_something():
    """A proposal that no admissible parameter set can explain has a clearly positive residual (a skull 0.6 m thick)."""
    tc, iso, s, w = furnace()
    loss = hr.residual_loss(*tens(0.6, iso, w), raw_from(TRUE), torch.as_tensor(np.array([tc]), dtype=D), torch.zeros(1, 3, dtype=D))
    assert loss.item() > 1.0


def test_missing_sensor_is_ignored():
    tc, iso, s, w = furnace()
    obs = torch.as_tensor(np.array([tc]), dtype=D)
    obs_bad = obs.clone()
    obs_bad[0, 1] = 5000.0
    miss = torch.tensor([[0.0, 1.0, 0.0]], dtype=D)
    a = hr.residual_loss(*tens(s, iso, w), raw_from(TRUE), obs, miss)
    b = hr.residual_loss(*tens(s, iso, w), raw_from(TRUE), obs_bad, miss)
    assert a.item() == pytest.approx(b.item())
    c = hr.residual_loss(*tens(s, iso, w), raw_from(TRUE), obs_bad, torch.zeros(1, 3, dtype=D))
    assert c.item() > a.item() + 1.0


def test_latents_stay_inside_their_ranges():
    raw = torch.tensor([[-50.0] * hr.N_LATENT, [50.0] * hr.N_LATENT, [0.0] * hr.N_LATENT], dtype=D)
    lat = hr.latents_from_raw(raw)
    for name in hr.LATENTS:
        lo, hi = hr.RANGES[name]
        assert torch.all(lat[name] >= lo - 1e-9) and torch.all(lat[name] <= hi + 1e-9)


def test_ceramic_never_exceeds_the_wall_and_carbon_is_not_negative():
    s, c, b = hr.split_layers(torch.tensor([-0.1, 0.1]), torch.tensor([0.2, 1.5]), torch.tensor([0.5, 0.3]))
    assert torch.all(s >= 0) and torch.all(b >= 0) and torch.all(c <= torch.tensor([0.2, 0.3]) + 1e-9)
    assert torch.allclose(c + b, torch.tensor([0.2, 1.5]))


def test_gradients_reach_the_proposals_and_the_latents():
    tc, iso, s, w = furnace()
    skull, isot, wall = (torch.tensor([v], dtype=D, requires_grad=True) for v in (s + 0.03, iso - 0.05, w - 0.05))
    raw = raw_from(TRUE).clone().requires_grad_(True)
    hr.residual_loss(skull, isot, wall, raw, torch.as_tensor(np.array([tc]), dtype=D), torch.zeros(1, 3, dtype=D)).backward()
    for t in (skull, isot, wall, raw):
        assert t.grad is not None and torch.all(torch.isfinite(t.grad)) and t.grad.abs().sum() > 0


def test_isotherm_at_the_hot_face_is_only_penalised_when_too_hot():
    """When the whole stack is colder than 1150 C the simulator returns the stack thickness: that must not be penalised."""
    p = dict(TRUE, h=14.0, c=0.1)
    tc, iso, s, w = furnace(0.0, 0.8, 0.1, p)
    assert iso == pytest.approx(0.9)                                    # nothing reaches 1150 C
    tc_res, iso_res = hr.residuals(*tens(s, iso, w), raw_from(p), torch.as_tensor(np.array([tc]), dtype=D), torch.zeros(1, 3, dtype=D))
    assert iso_res.item() == 0.0


# ------------------------------------------------------------------ the training loop
def synthetic_sets(n_furn=4, n_win=6, length=8, seed=0):
    rng = np.random.default_rng(seed)

    def split(n_f):
        X, y, y0, sc, day = [], [], [], [], []
        for f in range(n_f):
            for i in range(n_win):
                Xi = rng.normal(size=(length, 9)).astype(np.float32)
                Xi[:, 6:] = 0
                X.append(Xi)
                y.append(rng.normal(size=3) * 0.1)
                y0.append([0.05, 1.8, 1.7])
                sc.append(f)
                day.append(59 + 5 * i)
        return {"X": np.stack(X), "y": np.array(y), "y0": np.array(y0), "scenario": np.array(sc), "day": np.array(day)}

    return {"train": split(n_furn), "val": split(5)}


SCALER = {"mean": np.array([0, 0, 0, 240.0, 330.0, 420.0, 0, 0, 0]), "std": np.array([1, 1, 1, 60.0, 90.0, 120.0, 1, 1, 1])}
Y_STD = np.array([0.1, 0.2, 0.2])


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_readings_are_unscaled_with_the_train_scaler():
    X = torch.zeros(2, 3, 9)
    X[:, -1, 3:6] = torch.tensor([1.0, 0.0, -1.0])
    X[1, -1, 7] = 1.0
    tc, miss = rx.readings_from_scaled(X, SCALER)
    assert torch.allclose(tc[0], torch.tensor([300.0, 330.0, 300.0]))
    assert miss[1, 1] == 1 and miss[0].sum() == 0


@pytest.mark.parametrize("lam_r", [0.0, 0.5])
def test_training_runs_and_returns_three_outputs(lam_r):
    sets = synthetic_sets()
    model, hist, n_lab = rx.fit_residual(sets, Y_STD, SCALER, seed=0, lam_b=1.0, lam_m=1.0, lam_r=lam_r, frac=0.5, hidden=8, epochs=2)
    assert n_lab == 2 and len(hist) >= 1
    assert model(torch.as_tensor(sets["val"]["X"], dtype=torch.float32)).shape == (len(sets["val"]["X"]), 3)
    assert torch.all(torch.isfinite(weights(model)))


def test_unlabelled_furnaces_do_not_leak_their_labels_into_the_data_loss():
    a, b = synthetic_sets(), synthetic_sets()
    labelled = rx.choose_labelled(a["train"]["scenario"], 0.5, seed=0)
    other = ~np.isin(b["train"]["scenario"], list(labelled))
    b["train"]["y"][other] = 1e3                                       # scramble labels of unlabelled furnaces only
    kw = dict(seed=0, lam_b=0.0, lam_m=0.0, lam_r=0.0, frac=0.5, hidden=8, epochs=2)
    ma, _, _ = rx.fit_residual(a, Y_STD, SCALER, **kw)
    mb, _, _ = rx.fit_residual(b, Y_STD, SCALER, **kw)
    assert torch.allclose(weights(ma), weights(mb))
    kw["lam_r"] = 0.5                                                  # the residual uses readings and y0 only, never y
    ma, _, _ = rx.fit_residual(a, Y_STD, SCALER, **kw)
    mb, _, _ = rx.fit_residual(b, Y_STD, SCALER, **kw)
    assert torch.allclose(weights(ma), weights(mb))


def test_same_seed_and_share_choose_the_same_labelled_furnaces():
    sc = np.repeat(np.arange(20), 3)
    assert rx.choose_labelled(sc, 0.25, 3) == rx.choose_labelled(sc, 0.25, 3)
    assert len(rx.choose_labelled(sc, 0.25, 3)) == 5
    assert rx.choose_labelled(sc, 0.25, 3) != rx.choose_labelled(sc, 0.25, 4)


def test_residual_term_changes_the_trained_network():
    sets = synthetic_sets()
    kw = dict(seed=0, lam_b=0.0, lam_m=0.0, frac=1.0, hidden=8, epochs=2)
    m0, _, _ = rx.fit_residual(sets, Y_STD, SCALER, lam_r=0.0, **kw)
    m1, _, _ = rx.fit_residual(sets, Y_STD, SCALER, lam_r=1.0, **kw)
    assert not torch.allclose(weights(m0), weights(m1))


def test_saved_state_loads_into_an_identical_network():
    """--final rebuilds every network from its saved weights: predictions must match exactly."""
    sets = synthetic_sets()
    model, _, _ = rx.fit_residual(sets, Y_STD, SCALER, seed=0, lam_b=1.0, lam_m=1.0, lam_r=0.5, frac=1.0, hidden=rx.HIDDEN, epochs=1)
    again = rx.load_model({k: v.clone() for k, v in model.state_dict().items()})
    X = torch.as_tensor(sets["val"]["X"], dtype=torch.float32)
    model.eval(); again.eval()
    assert torch.equal(model(X), again(X))


def test_every_residual_method_has_a_tuned_weight():
    for name, (_, _, uses_residual) in rx.METHODS.items():
        assert (name in rx.LAMBDA_R) == uses_residual
