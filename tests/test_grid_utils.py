from modules.grid_utils import generate_obstacles, get_neighbors


def test_obstacles_do_not_overlap_start_or_goal():
    start = (0, 0)
    goal = (7, 7)
    obstacles = generate_obstacles(8, start, goal, obstacle_count=20)

    assert start not in obstacles
    assert goal not in obstacles


def test_neighbors_stay_inside_grid():
    neighbors = get_neighbors((0, 0), 8, set())

    assert set(neighbors) == {(1, 0), (0, 1)}


def test_neighbors_respect_obstacles():
    neighbors = get_neighbors((0, 0), 8, {(0, 1)})

    assert neighbors == [(1, 0)]
