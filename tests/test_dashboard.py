"""Tests for the dashboard (Week 9). Skipped when streamlit is not installed."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(REPO, "dashboard", "app.py")
sys.path.insert(0, os.path.join(REPO, "dashboard"))
sys.path.insert(0, os.path.join(REPO, "simulator"))
PAGES = ["Overview", "Results explorer", "Furnace replay", "Network what-if", "Simulate a furnace", "Heat-conduction loss"]


def test_numpy_gru_matches_pytorch():
    """The dashboard runs the GRU in NumPy; it must give what PyTorch gives."""
    torch = pytest.importorskip("torch")
    import export_models as em
    import train_gru as tg
    torch.manual_seed(0)
    net = tg.GRUNet(9, 16, 1, 3)
    w = {em.KEYS[k]: v.detach().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    X = np.random.default_rng(0).normal(size=(5, 60, 9)).astype(np.float32)
    ref = tg.predict(net, X)
    assert np.abs(em.numpy_gru_forward(w, X.astype(np.float64)) - ref).max() < 1e-4


@pytest.mark.parametrize("page", PAGES)
def test_each_page_runs_without_error(page):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_failed_sensors_change_the_predictions():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Network what-if").run()
    before = at.dataframe[-1].value.copy()
    at.multiselect[0].set_value(["TC3"]).run()
    assert not at.exception
    assert not before.equals(at.dataframe[-1].value)


def test_replay_sample_has_only_unseen_furnaces():
    pd = pytest.importorskip("pandas")
    d = pd.read_csv(os.path.join(REPO, "dashboard", "replay_sample.csv"))
    assert set(d.split) <= {"test", "test_ood"}          # never a training or validation furnace
    assert d.groupby(["split", "scenario"]).day.nunique().eq(730).all()


def test_heat_conduction_page_responds_to_its_controls():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Heat-conduction loss").run()
    assert not at.exception
    for split in ("fresh2_ood", "test"):
        at.radio(key="res_split").set_value(split).run()
        assert not at.exception, [e.value for e in at.exception]
    at.slider(key="res_k").set_value(2).run()
    at.radio(key="res_what").set_value("Impossible predictions").run()
    assert not at.exception, [e.value for e in at.exception]
