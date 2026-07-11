import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def encode_weather(weather):
    return 1 if weather == "Hujan" else 0


def get_synthetic_energy_data():
    features = np.array(
        [
            [0, 0, 0],
            [2, 2, 0],
            [4, 4, 0],
            [6, 6, 0],
            [8, 8, 0],
            [10, 10, 0],
            [12, 12, 0],
            [14, 12, 0],
            [2, 2, 1],
            [4, 4, 1],
            [6, 6, 1],
            [8, 8, 1],
            [10, 10, 1],
            [12, 12, 1],
            [16, 12, 1],
        ]
    )
    target = np.array([100, 94, 88, 82, 76, 70, 64, 58, 88, 82, 75, 68, 61, 54, 42])
    return features, target


def train_dummy_energy_model():
    training_data, target_energy = get_synthetic_energy_data()

    model = LinearRegression()
    model.fit(training_data, target_energy)
    return model


def predict_energy_remaining(route_length, obstacle_count, weather):
    model = train_dummy_energy_model()
    weather_encoded = encode_weather(weather)
    features = np.array([[route_length, obstacle_count, weather_encoded]])
    prediction = model.predict(features)[0]
    return float(np.clip(prediction, 0, 100))


def train_neural_energy_model():
    training_data, target_energy = get_synthetic_energy_data()
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(8, 4),
            activation="relu",
            solver="lbfgs",
            max_iter=2000,
            random_state=42,
        ),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(training_data, target_energy)

    return model


def predict_neural_energy_remaining(route_length, obstacle_count, weather):
    model = train_neural_energy_model()
    weather_encoded = encode_weather(weather)
    features = np.array([[route_length, obstacle_count, weather_encoded]])
    prediction = model.predict(features)[0]
    return float(np.clip(prediction, 0, 100))
