import numpy as np
import warnings

try:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError:
    ConvergenceWarning = Warning
    LinearRegression = None
    MLPRegressor = None
    StandardScaler = None
    make_pipeline = None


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
    if LinearRegression is None:
        return None

    training_data, target_energy = get_synthetic_energy_data()

    model = LinearRegression()
    model.fit(training_data, target_energy)
    return model


def predict_energy_remaining(route_length, obstacle_count, weather):
    model = train_dummy_energy_model()
    weather_encoded = encode_weather(weather)
    features = np.array([[route_length, obstacle_count, weather_encoded]])
    if model is None:
        prediction = fallback_linear_energy(route_length, obstacle_count, weather_encoded)
    else:
        prediction = model.predict(features)[0]
    return float(np.clip(prediction, 0, 100))


def train_neural_energy_model():
    if make_pipeline is None or StandardScaler is None or MLPRegressor is None:
        return None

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
    if model is None:
        prediction = fallback_neural_energy(route_length, obstacle_count, weather_encoded)
    else:
        prediction = model.predict(features)[0]
    return float(np.clip(prediction, 0, 100))


def fallback_linear_energy(route_length, obstacle_count, weather_encoded):
    return 100 - (2.55 * route_length) - (1.08 * obstacle_count) - (6.5 * weather_encoded)


def fallback_neural_energy(route_length, obstacle_count, weather_encoded):
    base_energy = fallback_linear_energy(route_length, obstacle_count, weather_encoded)
    nonlinear_penalty = 0.035 * route_length * obstacle_count
    rain_route_penalty = 0.45 * route_length * weather_encoded
    return base_energy - nonlinear_penalty - rain_route_penalty + 2.0
