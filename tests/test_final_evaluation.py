"""
Tests for simulator/final_evaluation.py (Week 8): the classical estimator on windows, the combinations of failed sensors,
and the guard that stops the test sets being used twice.
Run:  python -m pytest tests/test_final_evaluation.py -v
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator"))
import baselines as bl  # noqa: E402
import final_evaluation as fe  # noqa: E402
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402


def furnace_frame(n_furnaces=3, days=40, seed=0):
    """Small synthetic split: smooth readings with a slow drift, and labels that move with the readings."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_furnaces):
        base = np.array([300.0, 380.0, 450.0]) + rng.normal(0, 5, 3)
        for d in range(days):
            tc = base + d * np.array([0.1, 0.2, 0.3]) + rng.normal(0, 0.5, 3)
            rows.append(dict(scenario=s, day=d, TC1=tc[0], TC2=tc[1], TC3=tc[2],
                             iso1150_m=1.7 - 0.002 * d, remaining_m=1.8 - 0.002 * d, skull_m=0.05))
    return pd.DataFrame(rows)


def fitted_classical(df):
    return bl.ClassicalBaseline().fit(df)


def windows_for(df, days=(20, 30, 39)):
    ids = np.repeat(np.sort(df.scenario.unique()), len(days))
    return {"scenario": ids, "day": np.tile(np.array(days), df.scenario.nunique()), "y": np.zeros((len(ids), 3)), "y0": np.zeros((len(ids), 3))}


def test_combo_names():
    assert fe.combo_name(()) == "none"
    assert fe.combo_name((0,)) == "TC1"
    assert fe.combo_name((0, 2)) == "TC1+TC3"


def test_classical_predicts_zero_change_when_a_needed_sensor_is_out():
    df = furnace_frame()
    clf, win = fitted_classical(df), windows_for(df)
    for blank in ([True, False, False], [False, False, True]):                 # TC1 or TC3 out: no straight line to extrapolate
        mask = np.tile(blank, (len(win["day"]), 1))
        assert np.all(fe.classical_change_predictions(clf, df, win, mask) == 0.0)


def test_classical_losing_only_the_middle_sensor_changes_nothing():
    """The extrapolation uses TC1 and TC3 only, so losing TC2 must not change the estimate."""
    df = furnace_frame()
    clf, win = fitted_classical(df), windows_for(df)
    none = fe.classical_change_predictions(clf, df, win, np.zeros((len(win["day"]), 3), dtype=bool))
    no_tc2 = fe.classical_change_predictions(clf, df, win, np.tile([False, True, False], (len(win["day"]), 1)))
    assert np.allclose(none, no_tc2)


def test_classical_skull_change_is_always_zero_and_other_changes_respond_to_the_readings():
    df = furnace_frame()
    clf, win = fitted_classical(df), windows_for(df)
    pred = fe.classical_change_predictions(clf, df, win, np.zeros((len(win["day"]), 3), dtype=bool))
    assert np.all(pred[:, 0] == 0.0)
    assert np.abs(pred[:, 1]).max() > 0 and np.abs(pred[:, 2]).max() > 0


def test_classical_change_is_zero_at_the_reference_period():
    """A window ending on day 5 compares today with the median of days 0 to 9, which for a constant series is the same."""
    df = furnace_frame()
    df[["TC1", "TC2", "TC3"]] = [300.0, 380.0, 450.0]
    clf = bl.ClassicalBaseline().fit(furnace_frame())
    win = windows_for(df, days=(5, 9))
    pred = fe.classical_change_predictions(clf, df, win, np.zeros((len(win["day"]), 3), dtype=bool))
    assert np.allclose(pred, 0.0, atol=1e-9)


def test_evaluate_classical_returns_the_eight_combinations():
    df = furnace_frame()
    clf = fitted_classical(df)
    win = windows_for(df)
    win["y"] = np.random.default_rng(1).normal(size=(len(win["day"]), 3)) * 0.1
    rows = fe.evaluate_classical(clf, df, win)
    assert len(rows) == 8
    assert sorted(r["k_failed"] for r in rows) == [0, 1, 1, 1, 2, 2, 2, 3]


def test_evaluate_combos_covers_every_combination_and_matches_the_averaged_version():
    torch.manual_seed(0)
    model = tg.GRUNet(9, 4, 1, 3)
    rng = np.random.default_rng(0)
    n = 12
    va = {"X": rng.normal(size=(n, 10, 9)).astype(np.float32), "y": rng.normal(size=(n, 3)) * 0.1,
          "y0": np.tile([0.1, 1.5, 1.8], (n, 1)), "scenario": np.repeat([0, 1], 6), "day": np.tile(np.arange(6) * sd.STRIDE, 2)}
    y_std = np.array([0.05, 0.2, 0.2])
    combos = sd.evaluate_combos(model, va, y_std)
    assert [r["combo"] for r in combos] == [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    averaged = sd.evaluate_dropout(model, va, y_std)
    one_failed = np.mean([r["wall"] for r in combos if r["k_failed"] == 1])
    assert averaged[1]["wall"] == pytest.approx(one_failed, abs=1e-9)


def test_summarise_averages_combinations_then_seeds():
    base = dict(split="val", model="m", skull=0.0, iso=0.0, bounds_violation=0.0, regrowth=0.0, combo_name="x")
    runs = pd.DataFrame([dict(base, seed=0, k_failed=1, wall=0.2), dict(base, seed=0, k_failed=1, wall=0.4),
                         dict(base, seed=1, k_failed=1, wall=0.6), dict(base, seed=1, k_failed=1, wall=0.8)])
    t = fe.summarise(runs)
    assert t.loc[("val", "m", 1), ("wall", "mean")] == pytest.approx(0.5)             # seeds 0.3 and 0.7
    assert t.loc[("val", "m", 1), ("wall", "std")] == pytest.approx(np.std([0.3, 0.7], ddof=1))


def test_the_final_guard_blocks_a_second_run(tmp_path):
    path = tmp_path / "final_scores.csv"
    fe.check_final_allowed(str(path))                                              # nothing there yet: allowed
    path.write_text("done")
    with pytest.raises(SystemExit):
        fe.check_final_allowed(str(path))
    fe.check_final_allowed(str(path), again=True)                                  # explicit override
