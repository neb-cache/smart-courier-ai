from numbers import Number

from modules.energy_ml import (
    predict_energy_remaining,
    predict_neural_energy_remaining,
)


def test_linear_regression_prediction_is_numeric_and_clamped():
    prediction = predict_energy_remaining(8, 12, "Hujan")

    assert isinstance(prediction, Number)
    assert 0 <= prediction <= 100


def test_neural_network_prediction_is_numeric_and_clamped():
    prediction = predict_neural_energy_remaining(8, 12, "Hujan")

    assert isinstance(prediction, Number)
    assert 0 <= prediction <= 100
