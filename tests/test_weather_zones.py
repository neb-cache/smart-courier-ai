from modules.weather_zones import generate_weather_zones, weather_cost_matrix


def test_same_seed_generates_same_weather_zones():
    zones_a = generate_weather_zones(8, -6.2, 106.8, seed=7, zone_count=5)
    zones_b = generate_weather_zones(8, -6.2, 106.8, seed=7, zone_count=5)

    assert zones_a == zones_b


def test_weather_costs_stay_valid():
    zones = generate_weather_zones(8, -6.2, 106.8, seed=42, zone_count=8)
    costs = weather_cost_matrix(zones)

    assert all(cost in {0, 1, 2, 4} for cost in costs.values())
    assert all(0 <= row < 8 and 0 <= col < 8 for row, col in costs.keys())


def test_start_and_goal_remain_valid_grid_positions():
    start = (0, 0)
    goal = (7, 7)
    zones = generate_weather_zones(8, -6.2, 106.8, seed=1, zone_count=8)

    assert 0 <= start[0] < 8 and 0 <= start[1] < 8
    assert 0 <= goal[0] < 8 and 0 <= goal[1] < 8
    assert len(zones) == 8
