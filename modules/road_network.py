import math

import streamlit as st

try:
    import networkx as nx
except ImportError:
    nx = None

try:
    import osmnx as ox
except ImportError:
    ox = None


DEFAULT_DRIVING_SPEED_MPS = 13.89


@st.cache_resource(show_spinner=False)
def load_street_graph(center_lat, center_lon, distance_m=5000, network_type="drive"):
    if ox is None:
        raise RuntimeError(
            "OSMnx is not installed in this deployment environment. "
            "The dashboard still works, but real-road routing needs osmnx in requirements.txt."
        )

    try:
        return ox.graph_from_point(
            (center_lat, center_lon),
            dist=distance_m,
            network_type=network_type,
            simplify=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "OpenStreetMap road network could not be loaded. Check internet "
            "connection or reduce the search radius."
        ) from exc


def snap_to_nearest_node(graph, latitude, longitude):
    if ox is None:
        raise ValueError("OSMnx is not installed, so nearest-road snapping is unavailable.")

    try:
        node_id = ox.distance.nearest_nodes(graph, X=longitude, Y=latitude)
        node_data = graph.nodes[node_id]
        return node_id, (node_data["y"], node_data["x"])
    except Exception as exc:
        raise ValueError("No nearby drivable road node could be found.") from exc


def calculate_shortest_road_route(
    graph,
    origin_node,
    destination_node,
    weight="length",
):
    if nx is None:
        raise RuntimeError(
            "NetworkX is not installed in this deployment environment, so road routing is unavailable."
        )

    if origin_node == destination_node:
        return {
            "route_nodes": [origin_node],
            "distance_m": 0.0,
            "estimated_time_s": 0.0,
            "found": True,
        }

    try:
        route_nodes = nx.shortest_path(
            graph, origin_node, destination_node, weight=weight
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {
            "route_nodes": [],
            "distance_m": 0.0,
            "estimated_time_s": 0.0,
            "found": False,
        }

    distance_m, estimated_time_s, _, _ = summarize_route_costs(graph, route_nodes)
    edges_gdf = route_to_gdf_safe(graph, route_nodes, weight=weight)
    return {
        "route_nodes": route_nodes,
        "edges_gdf": edges_gdf,
        "distance_m": distance_m,
        "estimated_time_s": estimated_time_s,
        "found": True,
    }


def apply_weather_risk_to_graph(
    graph,
    weather_zones,
    traffic_weight_factor=1.0,
    weather_weight_factor=1.0,
):
    weighted_graph = graph.copy()

    for from_node, to_node, key, edge_data in weighted_graph.edges(keys=True, data=True):
        base_length = float(edge_data.get("length", 0) or 0)
        midpoint_lat, midpoint_lon = edge_midpoint(weighted_graph, from_node, to_node, edge_data)
        selected_zone = select_highest_risk_zone(midpoint_lat, midpoint_lon, weather_zones)

        if selected_zone:
            weather_penalty = (
                float(selected_zone.get("risk_cost", 0)) * 100.0 * weather_weight_factor
            )
            traffic_penalty = (
                float(selected_zone.get("traffic_probability", 0))
                * 100.0
                * traffic_weight_factor
            )
            weather_type = selected_zone.get("weather", "Unknown")
            rain_probability = float(selected_zone.get("rain_probability", 0))
            traffic_probability = float(selected_zone.get("traffic_probability", 0))
            selection_reason = (
                "Selected with simulated weather and traffic risk included."
            )
        else:
            weather_penalty = 0.0
            traffic_penalty = 0.0
            weather_type = "Clear / No zone"
            rain_probability = 0.0
            traffic_probability = 0.0
            selection_reason = "Selected by road distance; no weather zone overlap."

        edge_data["weather_type"] = weather_type
        edge_data["rain_probability"] = rain_probability
        edge_data["traffic_probability"] = traffic_probability
        edge_data["weather_penalty"] = weather_penalty
        edge_data["traffic_penalty"] = traffic_penalty
        edge_data["weighted_cost"] = base_length + weather_penalty + traffic_penalty
        edge_data["selection_reason"] = selection_reason

    return weighted_graph


def calculate_weather_aware_road_route(graph, origin_node, destination_node):
    if nx is None:
        raise RuntimeError(
            "NetworkX is not installed in this deployment environment, so weather-aware road routing is unavailable."
        )

    if origin_node == destination_node:
        return {
            "route_nodes": [origin_node],
            "distance_m": 0.0,
            "weather_penalty": 0.0,
            "traffic_penalty": 0.0,
            "total_weighted_cost": 0.0,
            "estimated_time_s": 0.0,
            "found": True,
        }

    try:
        route_nodes = nx.shortest_path(
            graph, origin_node, destination_node, weight="weighted_cost"
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {
            "route_nodes": [],
            "distance_m": 0.0,
            "weather_penalty": 0.0,
            "traffic_penalty": 0.0,
            "total_weighted_cost": 0.0,
            "estimated_time_s": 0.0,
            "found": False,
        }

    distance_m, estimated_time_s, weather_penalty, traffic_penalty = summarize_route_costs(
        graph, route_nodes
    )
    edges_gdf = route_to_gdf_safe(graph, route_nodes, weight="weighted_cost")
    return {
        "route_nodes": route_nodes,
        "edges_gdf": edges_gdf,
        "distance_m": distance_m,
        "weather_penalty": weather_penalty,
        "traffic_penalty": traffic_penalty,
        "total_weighted_cost": distance_m + weather_penalty + traffic_penalty,
        "estimated_time_s": estimated_time_s,
        "found": True,
    }


def route_nodes_to_geometry(graph, route_nodes):
    if len(route_nodes) < 2:
        return []

    edges_gdf = route_to_gdf_safe(graph, route_nodes)
    return route_gdf_to_latlon(graph, route_nodes, edges_gdf)["coordinates"]


def route_to_gdf_safe(graph, route_nodes, weight="length"):
    if len(route_nodes) < 2:
        return None
    if ox is None:
        return None
    try:
        return ox.routing.route_to_gdf(graph, route_nodes, weight=weight)
    except KeyError:
        return ox.routing.route_to_gdf(graph, route_nodes, weight="length")


def route_gdf_to_latlon(graph, route_nodes, edges_gdf):
    coordinates = []
    fallback_edges = []

    if edges_gdf is None or len(route_nodes) < 2:
        return {"coordinates": coordinates, "fallback_edges": fallback_edges}

    edge_rows = list(edges_gdf.itertuples())
    for index, (from_node, to_node) in enumerate(zip(route_nodes[:-1], route_nodes[1:])):
        row = edge_rows[index] if index < len(edge_rows) else None
        geometry = getattr(row, "geometry", None)

        if geometry is not None and hasattr(geometry, "coords"):
            segment_coords = [[lat, lon] for lon, lat in geometry.coords]
            from_coord = [graph.nodes[from_node]["y"], graph.nodes[from_node]["x"]]
            to_coord = [graph.nodes[to_node]["y"], graph.nodes[to_node]["x"]]

            forward_score = coordinate_distance(segment_coords[0], from_coord) + coordinate_distance(
                segment_coords[-1], to_coord
            )
            reverse_score = coordinate_distance(segment_coords[-1], from_coord) + coordinate_distance(
                segment_coords[0], to_coord
            )
            if reverse_score < forward_score:
                segment_coords.reverse()
        else:
            from_data = graph.nodes[from_node]
            to_data = graph.nodes[to_node]
            segment_coords = [[from_data["y"], from_data["x"]], [to_data["y"], to_data["x"]]]
            fallback_edges.append({"from_node": from_node, "to_node": to_node})

        if coordinates and segment_coords and coordinates[-1] == segment_coords[0]:
            coordinates.extend(segment_coords[1:])
        else:
            coordinates.extend(segment_coords)

    return {"coordinates": coordinates, "fallback_edges": fallback_edges}


def validate_folium_route_coordinates(coordinates, city_center=None):
    if len(coordinates or []) < 2:
        return False, "Route has fewer than two coordinates."

    for item in coordinates:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False, "Invalid coordinate shape."

        latitude, longitude = item
        if not (-90 <= latitude <= 90):
            return False, "Invalid latitude."
        if not (-180 <= longitude <= 180):
            return False, "Invalid longitude."

    return True, "Valid"


def coordinate_bounds(coordinates):
    if not coordinates:
        return {
            "min_latitude": None,
            "max_latitude": None,
            "min_longitude": None,
            "max_longitude": None,
        }

    latitudes = [coordinate[0] for coordinate in coordinates]
    longitudes = [coordinate[1] for coordinate in coordinates]
    return {
        "min_latitude": min(latitudes),
        "max_latitude": max(latitudes),
        "min_longitude": min(longitudes),
        "max_longitude": max(longitudes),
    }


def normalize_persisted_road_route(route_result, coordinates, segments):
    return {
        "nodes": route_result.get("route_nodes", []),
        "coordinates": coordinates or [],
        "summary": route_result,
        "segments": segments or [],
    }


def route_segment_geometries(graph, route_nodes, weight="length"):
    if len(route_nodes or []) < 2:
        return []

    edges_gdf = route_to_gdf_safe(graph, route_nodes, weight=weight)
    segment_geometries = []
    for index, (from_node, to_node) in enumerate(zip(route_nodes[:-1], route_nodes[1:])):
        single_edge_gdf = (
            edges_gdf.iloc[[index]]
            if edges_gdf is not None and index < len(edges_gdf)
            else None
        )
        geometry_result = route_gdf_to_latlon(graph, [from_node, to_node], single_edge_gdf)
        segment_geometries.append(
            {
                "from_node": from_node,
                "to_node": to_node,
                "coordinates": geometry_result["coordinates"],
                "fallback_edges": geometry_result["fallback_edges"],
            }
        )

    return segment_geometries


def get_route_segment_details(graph, route_nodes, weight="weighted_cost"):
    segments = []
    edges_gdf = route_to_gdf_safe(graph, route_nodes, weight=weight)
    edge_rows = list(edges_gdf.itertuples()) if edges_gdf is not None else []

    for index, (from_node, to_node) in enumerate(zip(route_nodes[:-1], route_nodes[1:])):
        edge_data = get_best_edge_data(graph, from_node, to_node, weight=weight)
        row = edge_rows[index] if index < len(edge_rows) else None
        length_m = float(edge_data.get("length", 0) or 0)
        travel_time_s = edge_data.get("travel_time")
        if travel_time_s is None:
            travel_time_s = length_m / DEFAULT_DRIVING_SPEED_MPS if length_m else None

        segments.append(
            {
                "from_node": from_node,
                "to_node": to_node,
                "ref": normalize_osm_value(edge_data.get("ref"), fallback=""),
                "road_name": normalize_osm_value(
                    edge_data.get("name"), fallback="Unnamed road"
                ),
                "road_type": normalize_osm_value(
                    edge_data.get("highway"), fallback="unknown"
                ),
                "length_m": length_m,
                "travel_time_s": travel_time_s,
                "weather_type": edge_data.get("weather_type", "No simulated weather"),
                "rain_probability": float(edge_data.get("rain_probability", 0) or 0),
                "traffic_probability": float(edge_data.get("traffic_probability", 0) or 0),
                "weather_penalty": float(edge_data.get("weather_penalty", 0) or 0),
                "traffic_penalty": float(edge_data.get("traffic_penalty", 0) or 0),
                "weighted_cost": float(edge_data.get("weighted_cost", length_m) or 0),
                "selection_reason": edge_data.get(
                    "selection_reason",
                    "Selected as part of the globally lowest weighted-cost route calculated on the current road graph.",
                ),
                "has_geometry": getattr(row, "geometry", None) is not None if row else False,
            }
        )

    return segments


def merge_consecutive_same_roads(segments):
    merged_rows = []
    for segment in segments:
        road_name = segment.get("road_name") or "Unnamed road"
        road_type = segment.get("road_type") or "unknown"
        if merged_rows and merged_rows[-1]["Road Name"] == road_name:
            row = merged_rows[-1]
            row["Distance"] += segment.get("length_m", 0)
            row["Estimated Time"] += segment.get("travel_time_s", 0) or 0
            row["Segment Cost"] += segment.get("weighted_cost", segment.get("length_m", 0))
            row["Rain Risk"] = max(row["Rain Risk"], segment.get("rain_probability", 0))
            row["Traffic Risk"] = max(row["Traffic Risk"], segment.get("traffic_probability", 0))
            if segment.get("weather_type") not in row["Weather Condition"]:
                row["Weather Condition"] += f", {segment.get('weather_type')}"
            continue

        merged_rows.append(
            {
                "Sequence": len(merged_rows) + 1,
                "Road Name": road_name,
                "Road Type": road_type,
                "Distance": segment.get("length_m", 0),
                "Estimated Time": segment.get("travel_time_s", 0) or 0,
                "Weather Condition": segment.get("weather_type", "No simulated weather"),
                "Rain Risk": segment.get("rain_probability", 0),
                "Traffic Risk": segment.get("traffic_probability", 0),
                "Segment Cost": segment.get("weighted_cost", segment.get("length_m", 0)),
                "Reason": segment.get(
                    "selection_reason",
                    "Selected as part of the globally lowest weighted-cost route calculated on the current road graph.",
                ),
            }
        )

    return merged_rows


def build_route_explanation(
    shortest_route_summary,
    weather_aware_route_summary,
    shortest_segments,
    weather_segments,
):
    shortest_distance = float(shortest_route_summary.get("distance_m", 0) or 0)
    weather_distance = float(weather_aware_route_summary.get("distance_m", 0) or 0)
    shortest_weather_penalty = sum(
        segment.get("weather_penalty", 0) for segment in shortest_segments
    )
    weather_weather_penalty = sum(
        segment.get("weather_penalty", 0) for segment in weather_segments
    )
    shortest_traffic_penalty = sum(
        segment.get("traffic_penalty", 0) for segment in shortest_segments
    )
    weather_traffic_penalty = sum(
        segment.get("traffic_penalty", 0) for segment in weather_segments
    )
    shortest_total = shortest_distance + shortest_weather_penalty + shortest_traffic_penalty
    weather_total = float(
        weather_aware_route_summary.get("total_weighted_cost", 0) or 0
    )

    distance_difference = weather_distance - shortest_distance
    rain_exposure_difference = weather_weather_penalty - shortest_weather_penalty
    traffic_difference = weather_traffic_penalty - shortest_traffic_penalty
    weighted_difference = weather_total - shortest_total

    severe_shortest = count_segments_by_weather(shortest_segments, "Hujan Deras")
    severe_weather = count_segments_by_weather(weather_segments, "Hujan Deras")
    high_risk_shortest = count_high_risk_segments(shortest_segments)
    high_risk_weather = count_high_risk_segments(weather_segments)
    severe_avoided = max(severe_shortest - severe_weather, 0)
    high_risk_avoided = max(high_risk_shortest - high_risk_weather, 0)

    if weather_total and weather_total < shortest_total:
        reduction = abs(weighted_difference) / shortest_total * 100 if shortest_total else 0
        distance_km = abs(distance_difference) / 1000
        main_reason = (
            f"The weather-aware route is recommended because it reduces simulated "
            f"risk-weighted cost by {reduction:.1f}%"
            + (f", although it adds {distance_km:.2f} km." if distance_difference > 0 else ".")
        )
    elif weather_total == shortest_total:
        main_reason = (
            "Both road routes have the same total weighted cost in this simulation."
        )
    else:
        main_reason = (
            "The shortest road route remains cheaper under the current simulated "
            "weather weights."
        )

    reasons = []
    if severe_avoided:
        reasons.append(f"Avoids {severe_avoided} heavy-rain road segment(s).")
    if high_risk_avoided:
        reasons.append(f"Avoids {high_risk_avoided} high-congestion road segment(s).")
    if distance_difference > 0:
        reasons.append(f"Adds {distance_difference:.0f} meters compared with shortest route.")
    elif distance_difference < 0:
        reasons.append(f"Saves {abs(distance_difference):.0f} meters compared with shortest route.")
    if weighted_difference < 0 and shortest_total:
        reasons.append(f"Reduces total risk-weighted cost by {reduction:.1f}%.")

    primary_roads = extract_unique_road_names(weather_segments)
    risky_roads = [
        f"{segment.get('road_name', 'Unnamed road')}: {segment.get('weather_type')}, "
        f"traffic probability {segment.get('traffic_probability', 0):.0%}"
        for segment in shortest_segments
        if segment.get("traffic_probability", 0) >= 0.7
        or segment.get("weather_type") in {"Hujan Sedang", "Hujan Deras"}
    ]

    avoided_risks = []
    if severe_avoided:
        avoided_risks.append("Heavy rain exposure")
    if high_risk_avoided:
        avoided_risks.append("High traffic probability segments")

    if weighted_difference < 0 and distance_difference > 0:
        tradeoff = (
            "The route is slightly longer but safer under the current simulated "
            "weather conditions."
        )
    elif weighted_difference < 0:
        tradeoff = "The route improves simulated risk-weighted cost."
    else:
        tradeoff = "The safer route does not beat the shortest route under current weights."

    return {
        "main_reason": main_reason,
        "reasons": reasons,
        "avoided_risks": avoided_risks,
        "tradeoff": tradeoff,
        "primary_roads": primary_roads,
        "risky_roads": risky_roads,
        "comparison": {
            "distance_difference_m": distance_difference,
            "rain_exposure_difference": rain_exposure_difference,
            "traffic_penalty_difference": traffic_difference,
            "weighted_cost_difference": weighted_difference,
            "severe_weather_zones_avoided": severe_avoided,
            "high_risk_segments_avoided": high_risk_avoided,
        },
    }


def summarize_route_costs(graph, route_nodes):
    distance_m = 0.0
    estimated_time_s = 0.0
    weather_penalty = 0.0
    traffic_penalty = 0.0

    for from_node, to_node in zip(route_nodes[:-1], route_nodes[1:]):
        edge_data = get_best_edge_data(graph, from_node, to_node)
        length_m = float(edge_data.get("length", 0) or 0)
        distance_m += length_m
        estimated_time_s += float(
            edge_data.get("travel_time", length_m / DEFAULT_DRIVING_SPEED_MPS) or 0
        )
        weather_penalty += float(edge_data.get("weather_penalty", 0) or 0)
        traffic_penalty += float(edge_data.get("traffic_penalty", 0) or 0)

    return distance_m, estimated_time_s, weather_penalty, traffic_penalty


def get_best_edge_data(graph, from_node, to_node, weight="weighted_cost"):
    edge_bundle = graph.get_edge_data(from_node, to_node)
    if not edge_bundle:
        raise ValueError(f"No edge found between {from_node} and {to_node}.")

    if isinstance(edge_bundle, dict) and all(
        isinstance(value, dict) for value in edge_bundle.values()
    ):
        return min(
            edge_bundle.values(),
            key=lambda data: float(data.get(weight, data.get("length", 0)) or 0),
        )

    return edge_bundle


def edge_geometry_to_latlon(graph, from_node, to_node, edge_data):
    geometry = edge_data.get("geometry")
    if geometry is not None and hasattr(geometry, "coords"):
        return [[lat, lon] for lon, lat in geometry.coords]

    from_data = graph.nodes[from_node]
    to_data = graph.nodes[to_node]
    return [[from_data["y"], from_data["x"]], [to_data["y"], to_data["x"]]]


def validate_route_geometry(graph, route_nodes, route_coordinates, summed_edge_length=None):
    diagnostics = {
        "valid": True,
        "warnings": [],
        "coordinate_count": len(route_coordinates or []),
        "route_node_count": len(route_nodes or []),
    }

    if len(route_nodes or []) <= 1:
        return diagnostics

    for from_node, to_node in zip(route_nodes[:-1], route_nodes[1:]):
        if not graph.has_edge(from_node, to_node):
            diagnostics["valid"] = False
            diagnostics["warnings"].append(f"Missing graph edge: {from_node} -> {to_node}")

    if len(route_coordinates or []) < len(route_nodes):
        diagnostics["valid"] = False
        diagnostics["warnings"].append("Generated coordinate count is too small for route node count.")

    if len(route_nodes) > 3 and len(route_coordinates or []) <= 3:
        diagnostics["valid"] = False
        diagnostics["warnings"].append("Route appears to be represented by too few giant straight segments.")

    start_coord = [graph.nodes[route_nodes[0]]["y"], graph.nodes[route_nodes[0]]["x"]]
    end_coord = [graph.nodes[route_nodes[-1]]["y"], graph.nodes[route_nodes[-1]]["x"]]
    if route_coordinates:
        if coordinate_distance(route_coordinates[0], start_coord) > 0.001:
            diagnostics["valid"] = False
            diagnostics["warnings"].append("Route geometry does not begin near snapped origin node.")
        if coordinate_distance(route_coordinates[-1], end_coord) > 0.001:
            diagnostics["valid"] = False
            diagnostics["warnings"].append("Route geometry does not end near snapped destination node.")

    geometry_length = polyline_length_m(route_coordinates)
    diagnostics["geometry_length_m"] = geometry_length
    diagnostics["summed_edge_length_m"] = summed_edge_length
    if summed_edge_length and geometry_length:
        ratio = geometry_length / summed_edge_length
        if ratio < 0.25 or ratio > 4:
            diagnostics["valid"] = False
            diagnostics["warnings"].append("Geometry length is not broadly consistent with summed edge length.")

    return diagnostics


def edge_midpoint(graph, from_node, to_node, edge_data):
    coordinates = edge_geometry_to_latlon(graph, from_node, to_node, edge_data)
    if not coordinates:
        from_data = graph.nodes[from_node]
        to_data = graph.nodes[to_node]
        return (from_data["y"] + to_data["y"]) / 2, (from_data["x"] + to_data["x"]) / 2

    latitude = sum(point[0] for point in coordinates) / len(coordinates)
    longitude = sum(point[1] for point in coordinates) / len(coordinates)
    return latitude, longitude


def select_highest_risk_zone(latitude, longitude, weather_zones):
    selected_zone = None
    selected_cost = -1

    for zone in weather_zones or []:
        try:
            distance = haversine_m(
                latitude,
                longitude,
                float(zone["latitude"]),
                float(zone["longitude"]),
            )
            if distance <= float(zone.get("radius", 0)):
                risk_cost = float(zone.get("risk_cost", 0))
                if risk_cost > selected_cost:
                    selected_zone = zone
                    selected_cost = risk_cost
        except (KeyError, TypeError, ValueError):
            continue

    return selected_zone


def haversine_m(lat1, lon1, lat2, lon2):
    radius_m = 6_371_000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    value = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius_m * math.atan2(math.sqrt(value), math.sqrt(1 - value))


def normalize_osm_value(value, fallback):
    if value is None:
        return fallback
    if isinstance(value, float) and math.isnan(value):
        return fallback
    if isinstance(value, (list, tuple, set)):
        values = [str(item) for item in value if item]
        return ", ".join(values) if values else fallback
    text = str(value).strip()
    return text if text else fallback


def count_segments_by_weather(segments, weather_type):
    return sum(1 for segment in segments if segment.get("weather_type") == weather_type)


def count_high_risk_segments(segments, threshold=0.7):
    return sum(
        1
        for segment in segments
        if float(segment.get("traffic_probability", 0) or 0) >= threshold
    )


def route_summary_row(route_type, summary, segments, recommendation):
    weather_penalty = sum(segment.get("weather_penalty", 0) for segment in segments)
    traffic_penalty = sum(segment.get("traffic_penalty", 0) for segment in segments)
    total_weighted_cost = summary.get(
        "total_weighted_cost", summary.get("distance_m", 0) + weather_penalty + traffic_penalty
    )
    return {
        "Route Type": route_type,
        "Distance": f"{summary.get('distance_m', 0):.0f} m",
        "Estimated Time": f"{summary.get('estimated_time_s', 0):.0f} s",
        "Rain Exposure": f"{weather_penalty:.1f}",
        "Traffic Penalty": f"{traffic_penalty:.1f}",
        "Weather Penalty": f"{weather_penalty:.1f}",
        "Total Weighted Cost": f"{total_weighted_cost:.1f}",
        "Recommendation": recommendation,
    }


def extract_unique_road_names(segments, limit=5):
    names = []
    for segment in segments:
        name = segment.get("road_name") or "Unnamed road"
        if name == "Unnamed road":
            continue
        if name not in names:
            names.append(name)
        if len(names) >= limit:
            break
    return names


def coordinate_distance(point_a, point_b):
    return math.sqrt((point_a[0] - point_b[0]) ** 2 + (point_a[1] - point_b[1]) ** 2)


def polyline_length_m(coordinates):
    if not coordinates or len(coordinates) < 2:
        return 0
    return sum(
        haversine_m(a[0], a[1], b[0], b[1])
        for a, b in zip(coordinates[:-1], coordinates[1:])
    )


def create_route_fingerprint(city, start, goal, radius, weather_seed, weather_zone_count):
    return {
        "city": city,
        "start": tuple(start),
        "goal": tuple(goal),
        "radius": int(radius),
        "weather_seed": int(weather_seed),
        "weather_zone_count": int(weather_zone_count),
    }


def road_route_state_is_current(state, current_fingerprint):
    return bool(state.get("road_routes_ready")) and state.get("road_route_fingerprint") == current_fingerprint


def clear_road_route_state(state, message=None):
    state["road_routes_ready"] = False
    state["road_shortest_route"] = None
    state["road_weather_route"] = None
    state["road_route_summary"] = None
    state["road_route_explanation"] = None
    state["road_segment_details"] = []
    state["road_route_comparison_df"] = None
    state["road_weather_zones"] = []
    state["road_graph_meta"] = {}
    state["road_route_fingerprint"] = None
    state["road_route_diagnostics"] = {}
    if message:
        state["road_route_error"] = message


def persist_road_route_state(
    state,
    fingerprint,
    shortest_route,
    weather_route,
    explanation,
    comparison_df,
    segment_details,
    weather_zones,
    graph_meta,
    shortest_segment_geometries,
    weather_segment_geometries,
    diagnostics,
):
    state["road_routes_ready"] = True
    state["road_route_fingerprint"] = fingerprint
    shortest_coordinates = diagnostics.get("shortest_coordinates") or flatten_segment_coordinates(
        shortest_segment_geometries
    )
    weather_coordinates = diagnostics.get("weather_coordinates") or flatten_segment_coordinates(
        weather_segment_geometries
    )
    state["road_shortest_route"] = normalize_persisted_road_route(
        shortest_route,
        shortest_coordinates,
        segment_details.get("shortest", []) if isinstance(segment_details, dict) else [],
    )
    state["road_weather_route"] = normalize_persisted_road_route(
        weather_route,
        weather_coordinates,
        segment_details.get("weather", []) if isinstance(segment_details, dict) else [],
    )
    state["road_route_summary"] = comparison_df
    state["road_route_explanation"] = explanation
    state["road_segment_details"] = segment_details
    state["road_route_comparison_df"] = comparison_df
    state["road_weather_zones"] = weather_zones
    state["road_graph_meta"] = graph_meta
    state["road_route_diagnostics"] = diagnostics
    state["road_route_error"] = None


def flatten_segment_coordinates(segment_geometries):
    coordinates = []
    for segment in segment_geometries or []:
        segment_coordinates = segment.get("coordinates", [])
        if coordinates and segment_coordinates and coordinates[-1] == segment_coordinates[0]:
            coordinates.extend(segment_coordinates[1:])
        else:
            coordinates.extend(segment_coordinates)
    return coordinates
