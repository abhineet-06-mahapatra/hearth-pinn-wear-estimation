"""Tests for simulator/followup.py: the day channel, the window summaries and the rules applied to outputs."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator"))
import followup as fu  # noqa: E402


def test_add_day_appends_one_scaled_channel():
    out = fu.add_day(np.zeros((2, 4, 9)), np.array([365, 730]))
    assert out.shape == (2, 4, 10)
    assert np.all(out[0, :, 9] == 0.5) and np.all(out[1, :, 9] == 1.0)


def test_summary_features_carry_the_day_only_when_present():
    X = np.zeros((3, 60, 9))
    assert fu.summary_features(X).shape == (3, 27)
    assert fu.summary_features(fu.add_day(X, np.array([9, 14, 19]))).shape == (3, 28)


def test_clip_outputs_removes_impossible_values():
    out = fu.clip_outputs(np.array([[-0.1, 2.0, 1.0], [0.1, -0.2, -0.3]]))
    np.testing.assert_allclose(out, [[0.0, 1.0, 1.0], [0.1, 0.0, 0.0]])


def test_running_min_is_per_furnace_in_day_order():
    pred = np.zeros((5, 3))
    pred[:, 2] = [-0.2, -0.1, -0.3, 0.0, 0.1]
    scenario, day = np.array([1, 1, 1, 2, 2]), np.array([10, 15, 20, 10, 15])
    out = fu.running_min_wall(pred, scenario, day)
    np.testing.assert_allclose(out[:, 2], [-0.2, -0.2, -0.3, 0.0, 0.0])
    assert pred[1, 2] == -0.1                                   # the input is not changed


def test_furnace_bootstrap_is_zero_for_identical_predictions():
    y = np.arange(20.0)
    low, high = fu.furnace_bootstrap(y, y + 1, y + 1, np.repeat(np.arange(4), 5), n_boot=50)
    assert low == 0 and high == 0
