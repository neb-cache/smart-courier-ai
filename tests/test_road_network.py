import networkx as nx
from shapely.geometry import LineString

from modules.road_network import (
    apply_weather_risk_to_graph,
    calculate_shortest_road_route,
    calculate_weather_aware_road_route,
    create_route_fingerprint,
    get_route_segment_details,
    merge_consecutive_same_roads,
    normalize_osm_value,
    route_gdf_to_latlon,
    route_nodes_to_geometry,
    snap_to_nearest_node,
    validate_folium_route_coordinates,
    validate_route_geometry,
)


def build_synthetic_graph():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "epsg:4326"
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=0.02, y=0.0)
    graph.add_node(3, x=0.0, y=0.01)
    graph.add_node(4, x=0.02, y=0.01)
    graph.add_edge(
        1,
        2,
        key=0,
        length=10.0,
        name="Risky shortcut",
        highway="primary",
        geometry=LineString([(0.0, 0.0), (0.02, 0.0)]),
    )
    graph.add_edge(1, 3, key=0, length=20.0, highway="residential")
    graph.add_edge(
        3,
        4,
        key=0,
        length=20.0,
        name=["Safe road", "Local connector"],
        highway=["residential", "secondary"],
        geometry=LineString([(0.0, 0.01), (0.02, 0.01)]),
    )
    graph.add_edge(4, 2, key=0, length=20.0, name="Goal road", highway="secondary")
    return graph


def test_snap_to_nearest_node_with_mock(monkeypatch):
    graph = build_synthetic_graph()

    def fake_nearest_nodes(_graph, X, Y):
        return 1

    monkeypatch.setattr("modules.road_network.ox.distance.nearest_nodes", fake_nearest_nodes)

    node_id, coordinate = snap_to_nearest_node(graph, 0.0, 0.0)

    assert node_id == 1
    assert coordinate == (0.0, 0.0)


def test_shortest_path_follows_graph_edges():
    graph = build_synthetic_graph()

    result = calculate_shortest_road_route(graph, 1, 2)

    assert result["found"] is True
    assert result["route_nodes"] == [1, 2]
    assert result["distance_m"] == 10.0


def test_weather_aware_path_avoids_high_penalty_edge():
    graph = build_synthetic_graph()
    zones = [
        {
            "latitude": 0.0,
            "longitude": 0.01,
            "weather": "Hujan Deras",
            "rain_probability": 0.85,
            "traffic_probability": 0.80,
            "risk_cost": 4,
            "radius": 500,
        }
    ]
    weighted_graph = apply_weather_risk_to_graph(graph, zones)

    result = calculate_weather_aware_road_route(weighted_graph, 1, 2)

    assert result["found"] is True
    assert result["route_nodes"] == [1, 3, 4, 2]
    assert result["distance_m"] == 60.0


def test_route_geometry_uses_edge_geometry_when_available():
    graph = build_synthetic_graph()

    geometry = route_nodes_to_geometry(graph, [1, 2])

    assert geometry == [[0.0, 0.0], [0.0, 0.02]]


def test_folium_coordinate_validation_accepts_latitude_longitude_pairs():
    valid, message = validate_folium_route_coordinates([[0.0, 0.0], [0.01, 0.02]])

    assert valid is True
    assert message == "Valid"


def test_folium_coordinate_validation_rejects_invalid_ranges():
    valid, message = validate_folium_route_coordinates([[107.0, -6.0], [108.0, -7.0]])

    assert valid is False
    assert message == "Invalid latitude."


def test_missing_edge_geometry_falls_back_to_node_coordinates():
    graph = build_synthetic_graph()

    geometry = route_nodes_to_geometry(graph, [1, 3])

    assert geometry == [[0.0, 0.0], [0.01, 0.0]]


def test_missing_road_name_returns_fallback_text():
    graph = build_synthetic_graph()

    details = get_route_segment_details(graph, [1, 3])

    assert details[0]["road_name"] == "Unnamed road"


def test_no_route_case_works():
    graph = build_synthetic_graph()

    result = calculate_shortest_road_route(graph, 2, 1)

    assert result["found"] is False
    assert result["route_nodes"] == []


def test_start_equals_goal_works():
    graph = build_synthetic_graph()

    result = calculate_shortest_road_route(graph, 1, 1)

    assert result["found"] is True
    assert result["route_nodes"] == [1]
    assert result["distance_m"] == 0.0


def test_reversed_linestring_geometry_is_corrected():
    graph = build_synthetic_graph()
    graph[1][2][0]["geometry"] = LineString([(0.02, 0.0), (0.0, 0.0)])
    edges_gdf = __import__("osmnx").routing.route_to_gdf(graph, [1, 2], weight="length")

    result = route_gdf_to_latlon(graph, [1, 2], edges_gdf)

    assert result["coordinates"] == [[0.0, 0.0], [0.0, 0.02]]


def test_duplicate_segment_endpoints_are_removed():
    graph = build_synthetic_graph()

    geometry = route_nodes_to_geometry(graph, [1, 3, 4])

    assert geometry.count([0.01, 0.0]) == 1


def test_road_name_values_in_list_form_are_normalized():
    assert normalize_osm_value(["Jl. A", "Jl. B"], "Unnamed road") == "Jl. A, Jl. B"


def test_consecutive_same_name_roads_are_merged():
    rows = merge_consecutive_same_roads(
        [
            {
                "road_name": "Jl. Test",
                "road_type": "primary",
                "length_m": 10,
                "travel_time_s": 1,
                "weather_type": "Cerah",
                "rain_probability": 0.1,
                "traffic_probability": 0.2,
                "weighted_cost": 10,
                "selection_reason": "Selected.",
            },
            {
                "road_name": "Jl. Test",
                "road_type": "primary",
                "length_m": 20,
                "travel_time_s": 2,
                "weather_type": "Cerah",
                "rain_probability": 0.1,
                "traffic_probability": 0.2,
                "weighted_cost": 20,
                "selection_reason": "Selected.",
            },
        ]
    )

    assert len(rows) == 1
    assert rows[0]["Distance"] == 30


def test_route_fingerprint_changes_when_weather_seed_changes():
    first = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 42, 8)
    second = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 43, 8)

    assert first != second


def test_suspicious_giant_straight_route_fails_validation():
    graph = build_synthetic_graph()
    diagnostics = validate_route_geometry(
        graph,
        [1, 3, 4, 2],
        [[0.0, 0.0], [0.0, 0.02]],
        summed_edge_length=60,
    )

    assert diagnostics["valid"] is False
