"""
Tests for simulator/sensor_dropout.py (Week 7): the masking, the random training masks and the evaluation loop.
Run:  python -m pytest tests/test_sensor_dropout.py -v
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator"))
import sensor_dropout as sd  # noqa: E402
import train_gru as tg  # noqa: E402


def windows(n=4, length=6, seed=0):
    """Scaled windows (n, length, 9): random changes and levels, missing flags 0."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, length, 9, generator=g)
    X[:, :, 6:] = 0.0
    return X


def test_masking_blanks_only_the_chosen_sensor():
    X = windows()
    mask = torch.tensor([[False, True, False]] * 4)
    out = sd.mask_sensors(X, mask)
    assert torch.all(out[:, :, 1] == 0) and torch.all(out[:, :, 4] == 0)          # sensor 2: change and level are zero
    assert torch.all(out[:, :, 7] == 1)                                           # sensor 2: missing flag is 1
    for j in (0, 2):                                                              # the other sensors are untouched
        assert torch.equal(out[:, :, j], X[:, :, j]) and torch.equal(out[:, :, 3 + j], X[:, :, 3 + j])
        assert torch.all(out[:, :, 6 + j] == 0)


def test_masking_does_not_change_the_input():
    X = windows()
    before = X.clone()
    sd.mask_sensors(X, torch.ones(4, 3, dtype=torch.bool))
    assert torch.equal(X, before)


def test_no_mask_is_the_identity():
    X = windows()
    assert torch.equal(sd.mask_sensors(X, torch.zeros(4, 3, dtype=torch.bool)), X)


def test_masking_works_per_window():
    X = windows()
    mask = torch.tensor([[True, False, False], [False, False, False], [False, False, True], [True, True, True]])
    out = sd.mask_sensors(X, mask)
    assert torch.all(out[0, :, 6] == 1) and torch.all(out[1, :, 6:] == 0) and torch.all(out[2, :, 8] == 1) and torch.all(out[3, :, 6:] == 1)
    assert torch.equal(out[1], X[1])


def test_an_already_missing_sensor_stays_flagged_when_not_masked():
    X = windows()
    X[0, :, 6] = 1.0                                                              # sensor 1 was already out in window 0
    out = sd.mask_sensors(X, torch.zeros(4, 3, dtype=torch.bool))
    assert torch.all(out[0, :, 6] == 1)


def test_random_training_mask_never_masks_all_three_sensors():
    mask = sd.random_training_mask(2000, np.random.default_rng(0), p=1.0)
    assert mask.shape == (2000, 3)
    assert mask.sum(axis=1).min() == 1 and mask.sum(axis=1).max() == 2


def test_random_training_mask_with_probability_zero_masks_nothing():
    assert not sd.random_training_mask(500, np.random.default_rng(0), p=0.0).any()


def test_random_training_mask_hits_about_the_requested_share():
    mask = sd.random_training_mask(4000, np.random.default_rng(1), p=0.5)
    assert mask.any(axis=1).mean() == pytest.approx(0.5, abs=0.04)


def test_random_training_mask_is_reproducible():
    a = sd.random_training_mask(100, np.random.default_rng(5))
    b = sd.random_training_mask(100, np.random.default_rng(5))
    assert np.array_equal(a, b)


def make_val(n_furnaces=2, per=6):
    n = n_furnaces * per
    rng = np.random.default_rng(0)
    return {"X": rng.normal(size=(n, 10, 9)).astype(np.float32), "y": rng.normal(size=(n, 3)) * 0.1,
            "y0": np.tile([0.1, 1.5, 1.8], (n, 1)), "scenario": np.repeat(np.arange(n_furnaces), per),
            "day": np.tile(np.arange(per) * sd.STRIDE, n_furnaces)}


def test_evaluation_gives_one_row_per_number_of_failed_sensors():
    torch.manual_seed(0)
    model = tg.GRUNet(9, 4, 1, 3)
    rows = sd.evaluate_dropout(model, make_val(), np.array([0.05, 0.2, 0.2]))
    assert [r["k_failed"] for r in rows] == [0, 1, 2, 3]
    for r in rows:
        assert set(r) == {"k_failed", "skull", "iso", "wall", "bounds_violation", "regrowth"}
        assert 0.0 <= r["bounds_violation"] <= 1.0


def test_with_all_sensors_failed_the_prediction_does_not_depend_on_the_readings():
    """k = 3 blanks every reading, so two validation sets that differ only in readings must score identically."""
    torch.manual_seed(0)
    model = tg.GRUNet(9, 4, 1, 3)
    a, b = make_val(), make_val()
    b["X"][:, :, :6] = b["X"][:, :, :6] + 5.0                                     # change the readings, not the 0/1 flags
    ra = sd.evaluate_dropout(model, a, np.array([0.05, 0.2, 0.2]))[3]
    rb = sd.evaluate_dropout(model, b, np.array([0.05, 0.2, 0.2]))[3]
    for key in ("skull", "iso", "wall"):
        assert ra[key] == pytest.approx(rb[key], abs=1e-6)


def test_label_names_the_two_main_settings():
    assert sd.label(0.0, 0.0) == "data only"
    assert sd.label(1.0, 1.0).startswith("physics-informed")
