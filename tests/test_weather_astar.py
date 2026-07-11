from algorithms.astar import astar_weather_aware


def test_weather_aware_astar_avoids_high_risk_cells():
    result = astar_weather_aware(
        start=(0, 0),
        goal=(0, 2),
        size=3,
        obstacles=set(),
        weather_costs={(0, 1): 10},
    )

    assert result["found"] is True
    assert (0, 1) not in result["path"]
    assert result["path_length"] == 4
    assert result["weather_risk_cost"] == 0
    assert result["total_cost"] == 4


def test_weather_aware_astar_returns_correct_total_cost():
    result = astar_weather_aware(
        start=(0, 0),
        goal=(0, 2),
        size=3,
        obstacles={(1, 0), (1, 1), (1, 2)},
        weather_costs={(0, 1): 2, (0, 2): 1},
    )

    assert result["found"] is True
    assert result["movement_cost"] == 2
    assert result["weather_risk_cost"] == 3
    assert result["total_cost"] == 5


def test_weather_aware_astar_no_route_case_works():
    result = astar_weather_aware(
        start=(0, 0),
        goal=(2, 2),
        size=3,
        obstacles={(0, 1), (1, 0)},
        weather_costs={},
    )

    assert result["found"] is False
    assert result["path"] == []


def test_weather_aware_astar_start_equals_goal_works():
    result = astar_weather_aware(
        start=(1, 1),
        goal=(1, 1),
        size=3,
        obstacles=set(),
        weather_costs={(1, 1): 4},
    )

    assert result["found"] is True
    assert result["path"] == [(1, 1)]
    assert result["total_cost"] == 0
