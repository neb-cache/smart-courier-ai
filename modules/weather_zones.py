import random

from modules.map_visualization import grid_to_latlon


WEATHER_PROFILES = {
    "Cerah": {
        "rain_probability": 0.10,
        "traffic_probability": 0.20,
        "risk_cost": 0,
        "color": "#facc15",
    },
    "Hujan Ringan": {
        "rain_probability": 0.40,
        "traffic_probability": 0.40,
        "risk_cost": 1,
        "color": "#93c5fd",
    },
    "Hujan Sedang": {
        "rain_probability": 0.65,
        "traffic_probability": 0.60,
        "risk_cost": 2,
        "color": "#2563eb",
    },
    "Hujan Deras": {
        "rain_probability": 0.85,
        "traffic_probability": 0.80,
        "risk_cost": 4,
        "color": "#1e3a8a",
    },
}


def generate_weather_zones(
    grid_size,
    center_lat,
    center_lon,
    seed=42,
    zone_count=8,
):
    rng = random.Random(seed)
    weather_names = list(WEATHER_PROFILES.keys())
    max_zones = min(zone_count, grid_size * grid_size)
    positions = rng.sample(
        [(row, col) for row in range(grid_size) for col in range(grid_size)],
        max_zones,
    )

    zones = []
    for position in positions:
        weather = rng.choice(weather_names)
        profile = WEATHER_PROFILES[weather]
        latitude, longitude = grid_to_latlon(position[0], position[1], center_lat, center_lon)
        zones.append(
            {
                "grid_position": position,
                "latitude": latitude,
                "longitude": longitude,
                "weather": weather,
                "rain_probability": profile["rain_probability"],
                "traffic_probability": profile["traffic_probability"],
                "risk_cost": profile["risk_cost"],
                "radius": rng.randint(180, 320),
            }
        )

    return zones


def weather_cost_matrix(weather_zones):
    return {zone["grid_position"]: zone["risk_cost"] for zone in weather_zones}


def render_weather_cost_grid(grid_size, weather_costs):
    return [
        [weather_costs.get((row, col), 0) for col in range(grid_size)]
        for row in range(grid_size)
    ]
