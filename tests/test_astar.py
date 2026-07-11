from algorithms.astar import astar, manhattan_distance


def test_astar_finds_valid_route():
    result = astar((0, 0), (2, 2), 3, set())

    assert result["found"] is True
    assert result["path"][0] == (0, 0)
    assert result["path"][-1] == (2, 2)
    assert result["path_length"] == 4
    assert result["total_cost"] == 4


def test_astar_handles_no_route():
    result = astar((0, 0), (2, 2), 3, {(0, 1), (1, 0)})

    assert result["found"] is False
    assert result["path"] == []
    assert result["path_length"] == 0


def test_astar_handles_start_equals_goal():
    result = astar((1, 1), (1, 1), 3, set())

    assert result["found"] is True
    assert result["path"] == [(1, 1)]
    assert result["path_length"] == 0


def test_manhattan_distance_returns_correct_result():
    assert manhattan_distance((0, 0), (7, 7)) == 14
    assert manhattan_distance((3, 5), (1, 2)) == 5
