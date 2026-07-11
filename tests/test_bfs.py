from algorithms.bfs import bfs


def test_bfs_finds_valid_route():
    result = bfs((0, 0), (2, 2), 3, set())

    assert result["found"] is True
    assert result["path"][0] == (0, 0)
    assert result["path"][-1] == (2, 2)
    assert result["path_length"] == 4
    assert result["total_cost"] == 4


def test_bfs_handles_no_route():
    result = bfs((0, 0), (2, 2), 3, {(0, 1), (1, 0)})

    assert result["found"] is False
    assert result["path"] == []
    assert result["path_length"] == 0


def test_bfs_handles_start_equals_goal():
    result = bfs((1, 1), (1, 1), 3, set())

    assert result["found"] is True
    assert result["path"] == [(1, 1)]
    assert result["path_length"] == 0
