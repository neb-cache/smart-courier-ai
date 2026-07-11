import pandas as pd

from modules.road_network import (
    clear_road_route_state,
    create_route_fingerprint,
    persist_road_route_state,
    road_route_state_is_current,
)


def build_state():
    return {}


def test_route_results_persist_when_fingerprint_unchanged():
    state = build_state()
    fingerprint = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 42, 8)

    persist_road_route_state(
        state,
        fingerprint,
        shortest_route={"found": True},
        weather_route={"found": True},
        explanation={"main_reason": "ok"},
        comparison_df=pd.DataFrame([{"Route Type": "Weather"}]),
        segment_details={"weather": [{"road_name": "Jl. Test"}]},
        weather_zones=[{"weather": "Cerah"}],
        graph_meta={"node_count": 1},
        shortest_segment_geometries=[{"coordinates": [[0, 0], [0, 1]]}],
        weather_segment_geometries=[{"coordinates": [[0, 0], [0, 1]]}],
        diagnostics={"valid": True},
    )

    assert road_route_state_is_current(state, fingerprint) is True
    assert state["road_routes_ready"] is True
    assert state["road_weather_route"]["summary"] == {"found": True}
    assert state["road_weather_route"]["coordinates"] == [[0, 0], [0, 1]]


def test_route_results_are_cleared_when_fingerprint_changes():
    state = build_state()
    old_fingerprint = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 42, 8)
    new_fingerprint = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 43, 8)

    persist_road_route_state(
        state,
        old_fingerprint,
        shortest_route={"found": True},
        weather_route={"found": True},
        explanation={"main_reason": "ok"},
        comparison_df=pd.DataFrame([{"Route Type": "Weather"}]),
        segment_details={"weather": [{"road_name": "Jl. Test"}]},
        weather_zones=[],
        graph_meta={},
        shortest_segment_geometries=[],
        weather_segment_geometries=[],
        diagnostics={},
    )
    if not road_route_state_is_current(state, new_fingerprint):
        clear_road_route_state(state, message="Configuration changed.")

    assert state["road_routes_ready"] is False
    assert state["road_weather_route"] is None
    assert state["road_route_explanation"] is None


def test_map_rendering_branch_executes_when_state_is_ready():
    state = build_state()
    fingerprint = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 42, 8)
    persist_road_route_state(
        state,
        fingerprint,
        shortest_route={"found": True},
        weather_route={"found": True},
        explanation={"main_reason": "ok"},
        comparison_df=pd.DataFrame([{"Route Type": "Weather"}]),
        segment_details={"weather": []},
        weather_zones=[],
        graph_meta={},
        shortest_segment_geometries=[{"coordinates": [[0, 0], [0, 1]]}],
        weather_segment_geometries=[{"coordinates": [[0, 0], [0, 1]]}],
        diagnostics={},
    )

    should_render = road_route_state_is_current(state, fingerprint)

    assert should_render is True


def test_explanation_does_not_show_without_valid_route_state():
    state = {"road_routes_ready": False, "road_route_explanation": {"main_reason": "stale"}}
    fingerprint = create_route_fingerprint("Jakarta", (0, 0), (7, 7), 2500, 42, 8)

    assert road_route_state_is_current(state, fingerprint) is False
