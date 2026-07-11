import inspect

import folium

from modules.map_visualization import (
    build_routed_map,
    create_courier_map,
    grid_to_latlon,
    normalize_route_coordinates,
    path_to_latlon,
)


def count_children_of_type(map_object, child_type):
    count = 0
    stack = list(map_object._children.values())
    while stack:
        child = stack.pop()
        if isinstance(child, child_type):
            count += 1
        stack.extend(getattr(child, "_children", {}).values())
    return count


def test_grid_coordinates_convert_correctly():
    lat, lon = grid_to_latlon(1, 2, -6.2, 106.8, lat_step=-0.003, lon_step=0.003)

    assert lat == -6.203
    assert lon == 106.806


def test_path_to_latlon_preserves_route_order():
    route = [(0, 0), (0, 1), (1, 1)]

    converted = path_to_latlon(route, -6.2, 106.8)

    assert converted == [[-6.2, 106.8], [-6.2, 106.803], [-6.203, 106.803]]


def test_grid_routes_are_not_passed_into_real_road_renderer():
    signature = inspect.signature(create_courier_map)

    assert "bfs_result" not in signature.parameters
    assert "astar_result" not in signature.parameters
    assert "weather_astar_result" not in signature.parameters


def test_segment_coordinates_can_be_flattened_for_road_renderer():
    coordinates = normalize_route_coordinates(
        [
            {"coordinates": [[-6.9, 107.6], [-6.901, 107.601]]},
            {"coordinates": [[-6.901, 107.601], [-6.902, 107.602]]},
        ]
    )

    assert coordinates == [[-6.9, 107.6], [-6.901, 107.601], [-6.902, 107.602]]


def test_routed_map_adds_two_visible_route_polylines_and_layer_control():
    shortest_coordinates = [[-6.9, 107.6], [-6.901, 107.601], [-6.902, 107.602]]
    weather_coordinates = [[-6.9, 107.6], [-6.903, 107.603], [-6.904, 107.604]]

    map_object = build_routed_map(
        (-6.9, 107.6),
        (0, 0),
        (7, 7),
        weather_zones=[],
        shortest_route_geometry=shortest_coordinates,
        weather_route_geometry=weather_coordinates,
    )

    assert count_children_of_type(map_object, folium.vector_layers.PolyLine) >= 2
    assert count_children_of_type(map_object, folium.map.LayerControl) == 1

    html = map_object.get_root().render()
    assert "#007BFF" in html
    assert "#A020F0" in html
    assert "Shortest Road Route" in html
    assert "Weather-Aware Road Route" in html
