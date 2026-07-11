import heapq
from time import perf_counter

from modules.grid_utils import get_neighbors


def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def build_result(start_time, found=False, path=None, nodes_explored=0):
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


def reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar(start, goal, size, obstacles):
    start_time = perf_counter()

    if start == goal:
        return build_result(start_time, found=True, path=[start], nodes_explored=1)

    open_set = []
    heapq.heappush(open_set, (manhattan_distance(start, goal), 0, start))

    came_from = {}
    g_score = {start: 0}
    visited = set()
    nodes_explored = 0

    while open_set:
        _, current_cost, current = heapq.heappop(open_set)

        if current in visited:
            continue

        visited.add(current)
        nodes_explored += 1

        if current == goal:
            path = reconstruct_path(came_from, current)
            return build_result(
                start_time,
                found=True,
                path=path,
                nodes_explored=nodes_explored,
            )

        for neighbor in get_neighbors(current, size, obstacles):
            tentative_g_score = current_cost + 1

            if tentative_g_score < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score = tentative_g_score + manhattan_distance(neighbor, goal)
                heapq.heappush(open_set, (f_score, tentative_g_score, neighbor))

    return build_result(start_time, found=False, nodes_explored=nodes_explored)


def build_weather_result(
    start_time,
    found=False,
    path=None,
    movement_cost=0,
    weather_risk_cost=0,
    nodes_explored=0,
):
    path = path or []
    path_length = max(len(path) - 1, 0) if found else 0
    total_cost = movement_cost + weather_risk_cost
    return {
        "path": path,
        "path_length": path_length,
        "movement_cost": movement_cost,
        "weather_risk_cost": weather_risk_cost,
        "total_cost": total_cost,
        "nodes_explored": nodes_explored,
        "execution_time": perf_counter() - start_time,
        "found": found,
    }


def astar_weather_aware(start, goal, size, obstacles, weather_costs):
    start_time = perf_counter()

    if start == goal:
        return build_weather_result(
            start_time,
            found=True,
            path=[start],
            movement_cost=0,
            weather_risk_cost=0,
            nodes_explored=1,
        )

    open_set = []
    heapq.heappush(open_set, (manhattan_distance(start, goal), 0, 0, 0, start))

    came_from = {}
    g_score = {start: 0}
    cost_parts = {start: (0, 0)}
    visited = set()
    nodes_explored = 0

    while open_set:
        _, current_total_cost, movement_cost, weather_risk_cost, current = heapq.heappop(
            open_set
        )

        if current in visited:
            continue

        visited.add(current)
        nodes_explored += 1

        if current == goal:
            path = reconstruct_path(came_from, current)
            final_movement_cost, final_weather_risk_cost = cost_parts[current]
            return build_weather_result(
                start_time,
                found=True,
                path=path,
                movement_cost=final_movement_cost,
                weather_risk_cost=final_weather_risk_cost,
                nodes_explored=nodes_explored,
            )

        for neighbor in get_neighbors(current, size, obstacles):
            neighbor_weather_cost = weather_costs.get(neighbor, 0)
            tentative_movement_cost = movement_cost + 1
            tentative_weather_cost = weather_risk_cost + neighbor_weather_cost
            tentative_total_cost = tentative_movement_cost + tentative_weather_cost

            if tentative_total_cost < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_total_cost
                cost_parts[neighbor] = (
                    tentative_movement_cost,
                    tentative_weather_cost,
                )
                f_score = tentative_total_cost + manhattan_distance(neighbor, goal)
                heapq.heappush(
                    open_set,
                    (
                        f_score,
                        tentative_total_cost,
                        tentative_movement_cost,
                        tentative_weather_cost,
                        neighbor,
                    ),
                )

    return build_weather_result(start_time, found=False, nodes_explored=nodes_explored)
