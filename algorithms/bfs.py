from collections import deque
from time import perf_counter

from modules.grid_utils import get_neighbors


def empty_result(start_time, found=False, path=None, nodes_explored=0):
    path = path or []
    path_length = max(len(path) - 1, 0) if found else 0
    return {
        "path": path,
        "path_length": path_length,
        "total_cost": path_length,
        "nodes_explored": nodes_explored,
        "execution_time": perf_counter() - start_time,
        "found": found,
    }


def bfs(start, goal, size, obstacles):
    start_time = perf_counter()

    if start == goal:
        return empty_result(start_time, found=True, path=[start], nodes_explored=1)

    queue = deque([(start, [start])])
    visited = {start}
    nodes_explored = 0

    while queue:
        current, path = queue.popleft()
        nodes_explored += 1

        for neighbor in get_neighbors(current, size, obstacles):
            if neighbor in visited:
                continue

            new_path = path + [neighbor]
            if neighbor == goal:
                return empty_result(
                    start_time,
                    found=True,
                    path=new_path,
                    nodes_explored=nodes_explored + 1,
                )

            visited.add(neighbor)
            queue.append((neighbor, new_path))

    return empty_result(start_time, found=False, nodes_explored=nodes_explored)
