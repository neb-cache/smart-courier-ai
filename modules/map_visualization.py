try:
    import folium
except ImportError:
    folium = None

from modules.road_network import route_gdf_to_latlon, route_to_gdf_safe


CITY_CENTERS = {
    "Jakarta": (-6.200000, 106.816666),
    "Bandung": (-6.917464, 107.619123),
    "Surabaya": (-7.257472, 112.752090),
}

DEFAULT_CITY = "Jakarta"
DEFAULT_LAT_STEP = -0.003
DEFAULT_LON_STEP = 0.003


class DependencyMissingMap:
    def __init__(self, package_name):
        self.package_name = package_name

    def get_root(self):
        return self

    def render(self):
        return f"""
        <div style="
            min-height: 620px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #111827;
            color: #f8fafc;
            border: 1px solid #ef4444;
            border-radius: 12px;
            font-family: system-ui, sans-serif;
            padding: 32px;
            text-align: center;
        ">
            <div>
                <h2 style="margin: 0 0 12px;">Map dependency is missing</h2>
                <p style="margin: 0 0 8px;">
                    Package <strong>{self.package_name}</strong> belum terinstall di environment deploy.
                </p>
                <p style="margin: 0;">
                    Pastikan <code>requirements.txt</code> sudah dipush ke GitHub, lalu Clear cache and reboot di Streamlit Cloud.
                </p>
            </div>
        </div>
        """

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            file.write(self.render())


def grid_to_latlon(
    row,
    col,
    center_lat,
    center_lon,
    lat_step=DEFAULT_LAT_STEP,
    lon_step=DEFAULT_LON_STEP,
):
    latitude = center_lat + row * lat_step
    longitude = center_lon + col * lon_step
    return latitude, longitude


def path_to_latlon(path, center_lat, center_lon):
    return [
        list(grid_to_latlon(row, col, center_lat, center_lon))
        for row, col in path
    ]


def create_courier_map(
    size,
    start,
    goal,
    obstacles,
    center_lat,
    center_lon,
    weather_zones=None,
    road_graph=None,
    shortest_road_route=None,
    weather_road_route=None,
    shortest_segments=None,
    weather_segments=None,
):
    if folium is None:
        return DependencyMissingMap("folium")

    city_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    start_lat, start_lon = grid_to_latlon(start[0], start[1], center_lat, center_lon)
    goal_lat, goal_lon = grid_to_latlon(goal[0], goal[1], center_lat, center_lon)

    marker_group = folium.FeatureGroup(name="Start and Goal", show=True)
    weather_group = folium.FeatureGroup(name="Weather Zones", show=True)
    shortest_route_group = folium.FeatureGroup(name="Shortest Road Route", show=False)
    weather_route_group = folium.FeatureGroup(name="Weather-Aware Road Route", show=True)
    segment_detail_group = folium.FeatureGroup(name="Route Segment Details", show=True)

    folium.Marker(
        [start_lat, start_lon],
        popup=(
            f"Warehouse / Start<br>Grid: {start}<br>"
            f"Lat/Lon: {start_lat:.6f}, {start_lon:.6f}"
        ),
        tooltip="Warehouse / Start",
        icon=folium.Icon(color="green", icon="truck", prefix="fa"),
    ).add_to(marker_group)

    folium.Marker(
        [goal_lat, goal_lon],
        popup=(
            f"Customer / Goal<br>Grid: {goal}<br>"
            f"Lat/Lon: {goal_lat:.6f}, {goal_lon:.6f}"
        ),
        tooltip="Customer / Goal",
        icon=folium.Icon(color="orange", icon="home", prefix="fa"),
    ).add_to(marker_group)

    for zone in weather_zones or []:
        color = get_weather_color(zone["weather"])
        folium.Circle(
            [zone["latitude"], zone["longitude"]],
            radius=zone["radius"],
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.22,
            popup=(
                f"Weather: {zone['weather']}<br>"
                f"Rain probability: {zone['rain_probability']:.2f}<br>"
                f"Traffic probability: {zone['traffic_probability']:.2f}<br>"
                f"Risk cost: {zone['risk_cost']}<br>"
                f"Grid position: {zone['grid_position']}"
            ),
            tooltip=f"Weather zone: {zone['weather']}",
        ).add_to(weather_group)

    if road_graph is not None:
        if shortest_road_route and shortest_road_route.get("found"):
            add_road_route_segments(
                shortest_route_group,
                segment_detail_group,
                road_graph,
                shortest_road_route["route_nodes"],
                shortest_segments or [],
                "#2563eb",
                "Shortest Road Route",
            )
        if weather_road_route and weather_road_route.get("found"):
            add_road_route_segments(
                weather_route_group,
                segment_detail_group,
                road_graph,
                weather_road_route["route_nodes"],
                weather_segments or [],
                "#9333ea",
                "Weather-Aware Road Route",
            )

    marker_group.add_to(city_map)
    weather_group.add_to(city_map)
    shortest_route_group.add_to(city_map)
    weather_route_group.add_to(city_map)
    segment_detail_group.add_to(city_map)
    add_map_legend(city_map)
    folium.LayerControl().add_to(city_map)
    return city_map


def build_interactive_road_map(
    city_center,
    start,
    goal,
    weather_zones=None,
    shortest_route_geometry=None,
    weather_route_geometry=None,
    shortest_segments=None,
    weather_segments=None,
):
    if folium is None:
        return DependencyMissingMap("folium")

    center_lat, center_lon = city_center
    city_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    start_lat, start_lon = grid_to_latlon(start[0], start[1], center_lat, center_lon)
    goal_lat, goal_lon = grid_to_latlon(goal[0], goal[1], center_lat, center_lon)

    marker_group = folium.FeatureGroup(name="Start and Goal", show=True)
    weather_group = folium.FeatureGroup(name="Weather Zones", show=True)
    shortest_route_group = folium.FeatureGroup(name="Shortest Road Route", show=True)
    weather_route_group = folium.FeatureGroup(name="Weather-Aware Road Route", show=True)
    segment_detail_group = folium.FeatureGroup(name="Route Segment Details", show=True)

    folium.Marker(
        [start_lat, start_lon],
        popup=f"Warehouse / Start<br>Grid: {start}<br>Lat/Lon: {start_lat:.6f}, {start_lon:.6f}",
        tooltip="Warehouse / Start",
        icon=folium.Icon(color="green", icon="truck", prefix="fa"),
    ).add_to(marker_group)
    folium.Marker(
        [goal_lat, goal_lon],
        popup=f"Customer / Goal<br>Grid: {goal}<br>Lat/Lon: {goal_lat:.6f}, {goal_lon:.6f}",
        tooltip="Customer / Goal",
        icon=folium.Icon(color="orange", icon="home", prefix="fa"),
    ).add_to(marker_group)

    for zone in weather_zones or []:
        color = get_weather_color(zone["weather"])
        folium.Circle(
            [zone["latitude"], zone["longitude"]],
            radius=zone["radius"],
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.22,
            popup=(
                f"Weather: {zone['weather']}<br>"
                f"Rain probability: {zone['rain_probability']:.2f}<br>"
                f"Traffic probability: {zone['traffic_probability']:.2f}<br>"
                f"Risk cost: {zone['risk_cost']}<br>"
                f"Grid position: {zone['grid_position']}"
            ),
            tooltip=f"Weather zone: {zone['weather']}",
        ).add_to(weather_group)

    marker_group.add_to(city_map)
    weather_group.add_to(city_map)
    shortest_coordinates = normalize_route_coordinates(shortest_route_geometry or [])
    weather_coordinates = normalize_route_coordinates(weather_route_geometry or [])
    add_explicit_route_polyline(
        shortest_route_group,
        shortest_coordinates,
        "#007BFF",
        "Shortest Road Route",
    )
    add_explicit_route_polyline(
        weather_route_group,
        weather_coordinates,
        "#A020F0",
        "Weather-Aware Road Route",
    )
    shortest_route_group.add_to(city_map)
    weather_route_group.add_to(city_map)
    add_route_visibility_markers(city_map, shortest_coordinates, weather_coordinates)
    segment_detail_group.add_to(city_map)
    add_map_legend(city_map)
    all_route_coordinates = shortest_coordinates + weather_coordinates
    if all_route_coordinates:
        city_map.fit_bounds(all_route_coordinates)
    folium.LayerControl(collapsed=False).add_to(city_map)
    return city_map


def build_base_map(city_center, start, goal, weather_zones=None):
    map_object = build_interactive_road_map(
        city_center,
        start,
        goal,
        weather_zones=weather_zones,
        shortest_route_geometry=[],
        weather_route_geometry=[],
        shortest_segments=[],
        weather_segments=[],
    )
    return map_object


def build_routed_map(
    city_center,
    start,
    goal,
    weather_zones=None,
    shortest_route_geometry=None,
    weather_route_geometry=None,
    shortest_segments=None,
    weather_segments=None,
):
    map_object = build_interactive_road_map(
        city_center,
        start,
        goal,
        weather_zones=weather_zones,
        shortest_route_geometry=shortest_route_geometry or [],
        weather_route_geometry=weather_route_geometry or [],
        shortest_segments=shortest_segments or [],
        weather_segments=weather_segments or [],
    )
    return map_object


def add_persisted_route_segments(
    route_group,
    detail_group,
    segment_geometries,
    segment_details,
    color,
    route_name,
):
    for index, segment in enumerate(segment_geometries):
        geometry = segment.get("coordinates", [])
        if not geometry:
            continue
        details = segment_details[index] if index < len(segment_details) else {}
        popup = build_segment_popup(route_name, details)
        tooltip = (
            f"{details.get('road_name', 'Unnamed road')} - "
            f"{details.get('length_m', 0):.0f} m - "
            f"{details.get('weather_type', 'No simulated weather')}"
        )
        folium.PolyLine(
            geometry,
            color=color,
            weight=6,
            opacity=0.86,
            popup=popup,
            tooltip=tooltip,
        ).add_to(route_group)
        midpoint = geometry[len(geometry) // 2]
        folium.CircleMarker(
            midpoint,
            radius=3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            popup=popup,
            tooltip=tooltip,
        ).add_to(detail_group)


def normalize_route_coordinates(route_geometry):
    if not route_geometry:
        return []

    if isinstance(route_geometry[0], dict):
        coordinates = []
        for segment in route_geometry:
            segment_coordinates = segment.get("coordinates", [])
            if coordinates and segment_coordinates and coordinates[-1] == segment_coordinates[0]:
                coordinates.extend(segment_coordinates[1:])
            else:
                coordinates.extend(segment_coordinates)
        return coordinates

    return route_geometry


def add_explicit_route_polyline(route_group, coordinates, color, route_name):
    if len(coordinates or []) < 2:
        return

    folium.PolyLine(
        locations=coordinates,
        color=color,
        weight=8,
        opacity=1.0,
        tooltip=route_name,
    ).add_to(route_group)


def add_route_visibility_markers(map_object, shortest_coordinates, weather_coordinates):
    marker_specs = []
    if shortest_coordinates:
        marker_specs.extend(
            [
                ("Shortest-route start", shortest_coordinates[0], "blue"),
                (
                    "Shortest-route midpoint",
                    shortest_coordinates[len(shortest_coordinates) // 2],
                    "blue",
                ),
                ("Shortest-route end", shortest_coordinates[-1], "blue"),
            ]
        )
    if weather_coordinates:
        marker_specs.append(
            (
                "Weather-aware route midpoint",
                weather_coordinates[len(weather_coordinates) // 2],
                "purple",
            )
        )

    for tooltip, location, color in marker_specs:
        folium.CircleMarker(
            location=location,
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            tooltip=tooltip,
        ).add_to(map_object)


def add_road_route_segments(
    route_group,
    detail_group,
    graph,
    route_nodes,
    segment_details,
    color,
    route_name,
):
    edges_gdf = route_to_gdf_safe(graph, route_nodes, weight="weighted_cost")
    for index, (from_node, to_node) in enumerate(zip(route_nodes[:-1], route_nodes[1:])):
        single_edge_gdf = (
            edges_gdf.iloc[[index]]
            if edges_gdf is not None and index < len(edges_gdf)
            else None
        )
        geometry_result = route_gdf_to_latlon(graph, [from_node, to_node], single_edge_gdf)
        geometry = geometry_result["coordinates"]
        details = segment_details[index] if index < len(segment_details) else {}
        popup = build_segment_popup(route_name, details)
        tooltip = (
            f"{details.get('road_name', 'Unnamed road')} - "
            f"{details.get('length_m', 0):.0f} m - "
            f"{details.get('weather_type', 'No simulated weather')}"
        )

        folium.PolyLine(
            geometry,
            color=color,
            weight=6,
            opacity=0.86,
            popup=popup,
            tooltip=tooltip,
        ).add_to(route_group)

        if geometry:
            midpoint = geometry[len(geometry) // 2]
            folium.CircleMarker(
                midpoint,
                radius=3,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.9,
                popup=popup,
                tooltip=tooltip,
            ).add_to(detail_group)


def build_segment_popup(route_name, details):
    return folium.Popup(
        f"""
        <b>{route_name}</b><br>
        Road: {details.get('road_name', 'Unnamed road')}<br>
        Road type: {details.get('road_type', 'unknown')}<br>
        Distance: {details.get('length_m', 0):.0f} m<br>
        Estimated time: {details.get('travel_time_s', 0) or 0:.0f} s<br>
        Weather: {details.get('weather_type', 'No simulated weather')}<br>
        Rain probability: {details.get('rain_probability', 0):.2f}<br>
        Traffic probability: {details.get('traffic_probability', 0):.0%}<br>
        Weather penalty: {details.get('weather_penalty', 0):.1f}<br>
        Traffic penalty: {details.get('traffic_penalty', 0):.1f}<br>
        Weighted cost: {details.get('weighted_cost', details.get('length_m', 0)):.1f}<br>
        Route role: {route_name}<br>
        Selection explanation: {details.get('selection_reason', 'Selected as part of the route.')}
        """,
        max_width=340,
    )


def get_weather_color(weather):
    colors = {
        "Cerah": "#facc15",
        "Hujan Ringan": "#93c5fd",
        "Hujan Sedang": "#2563eb",
        "Hujan Deras": "#1e3a8a",
    }
    return colors.get(weather, "#94a3b8")


def add_map_legend(city_map):
    legend_html = """
    <div style="
        position: fixed;
        bottom: 32px;
        left: 32px;
        z-index: 9999;
        background: white;
        color: #111827;
        padding: 12px 14px;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        font-size: 13px;
        line-height: 1.45;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.18);
    ">
        <b>Road Map Legend</b><br>
        <span style="color:#16a34a;">●</span> Green marker: Warehouse<br>
        <span style="color:#f97316;">●</span> Orange marker: Customer<br>
        <span style="color:#2563eb;">━</span> Blue route: Shortest Road Route<br>
        <span style="color:#9333ea;">━</span> Purple route: Weather-Aware Road Route<br>
        <span style="color:#2563eb;">●</span> Blue/yellow circles: Weather zones
    </div>
    """
    city_map.get_root().html.add_child(folium.Element(legend_html))
