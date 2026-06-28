import numpy as np
from sklearn.linear_model import LinearRegression


def train_dummy_energy_model():
    # Features: route_length, obstacle_count, weather_encoded
    training_data = np.array(
        [
            [0, 0, 0],
            [4, 4, 0],
            [8, 8, 0],
            [12, 12, 0],
            [4, 4, 1],
            [8, 8, 1],
            [12, 12, 1],
            [16, 12, 1],
        ]
    )
    target_energy = np.array([100, 88, 76, 64, 82, 68, 54, 42])

    model = LinearRegression()
    model.fit(training_data, target_energy)
    return model


def predict_energy_remaining(route_length, obstacle_count, weather):
    model = train_dummy_energy_model()
    weather_encoded = 1 if weather == "Hujan" else 0
    features = np.array([[route_length, obstacle_count, weather_encoded]])
    prediction = model.predict(features)[0]
    return float(np.clip(prediction, 0, 100))
