import numpy as np
import pytest

from afriflood.calibration import apply_temperature, expected_calibration_error


def test_temperature_one_is_sigmoid() -> None:
    probabilities = apply_temperature(np.array([-2.0, 0.0, 2.0]), temperature=1.0)
    assert probabilities[0] < probabilities[1] < probabilities[2]
    assert probabilities[1] == pytest.approx(0.5)


def test_temperature_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        apply_temperature(np.array([1.0]), temperature=0.0)


def test_ece_perfect_predictions_are_zero() -> None:
    assert (
        expected_calibration_error(np.array([0.0, 1.0]), np.array([0, 1]), bins=5)
        == 0.0
    )


def test_ece_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        expected_calibration_error(np.array([0.4]), np.array([0, 1]))
