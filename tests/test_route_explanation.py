from modules.road_network import build_route_explanation


def test_explanation_values_are_calculated_correctly():
    shortest_summary = {"distance_m": 100.0, "estimated_time_s": 10.0, "found": True}
    weather_summary = {
        "distance_m": 120.0,
        "weather_penalty": 10.0,
        "traffic_penalty": 5.0,
        "total_weighted_cost": 135.0,
        "estimated_time_s": 12.0,
        "found": True,
    }
    shortest_segments = [
        {
            "road_name": "Jl. Risky",
            "weather_type": "Hujan Deras",
            "weather_penalty": 50.0,
            "traffic_penalty": 20.0,
            "traffic_probability": 0.8,
        }
    ]
    weather_segments = [
        {
            "road_name": "Jl. Safe",
            "weather_type": "Hujan Ringan",
            "weather_penalty": 10.0,
            "traffic_penalty": 5.0,
            "traffic_probability": 0.4,
        }
    ]

    explanation = build_route_explanation(
        shortest_summary,
        weather_summary,
        shortest_segments,
        weather_segments,
    )

    assert explanation["comparison"]["distance_difference_m"] == 20.0
    assert explanation["comparison"]["weighted_cost_difference"] == -35.0
    assert explanation["comparison"]["severe_weather_zones_avoided"] == 1
    assert explanation["comparison"]["high_risk_segments_avoided"] == 1
    assert explanation["reasons"]
    assert explanation["primary_roads"] == ["Jl. Safe"]
    assert all("Jl. Safe" in explanation["primary_roads"] for _ in explanation["primary_roads"])
