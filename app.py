import pandas as pd
import streamlit as st

from algorithms.astar import astar
from algorithms.bfs import bfs
from algorithms.minimax import (
    check_winner,
    find_best_move,
)
from modules.bayes_weather import calculate_weather_risk
from modules.energy_ml import predict_energy_remaining
from modules.grid_utils import generate_obstacles, render_grid_data, render_grid_html


GRID_SIZE = 8


def initialize_state():
    if "obstacles" not in st.session_state:
        st.session_state.obstacles = set()
    if "bfs_result" not in st.session_state:
        st.session_state.bfs_result = None
    if "astar_result" not in st.session_state:
        st.session_state.astar_result = None
    if "comparison" not in st.session_state:
        st.session_state.comparison = None
    if "ttt_board" not in st.session_state:
        st.session_state.ttt_board = [""] * 9
    if "ttt_game_over" not in st.session_state:
        st.session_state.ttt_game_over = False
    if "ttt_winner" not in st.session_state:
        st.session_state.ttt_winner = None
    if "ttt_pruning_log" not in st.session_state:
        st.session_state.ttt_pruning_log = []
    if "ttt_ai_last_move" not in st.session_state:
        st.session_state.ttt_ai_last_move = None
    if "ttt_status" not in st.session_state:
        st.session_state.ttt_status = "Human turn."


def reset_results():
    st.session_state.bfs_result = None
    st.session_state.astar_result = None
    st.session_state.comparison = None


def reset_tic_tac_toe():
    st.session_state.ttt_board = [""] * 9
    st.session_state.ttt_game_over = False
    st.session_state.ttt_winner = None
    st.session_state.ttt_pruning_log = []
    st.session_state.ttt_ai_last_move = None
    st.session_state.ttt_status = "Human turn."


def result_to_row(algorithm_name, result):
    return {
        "Algorithm": algorithm_name,
        "Found": result["found"],
        "Nodes Explored": result["nodes_explored"],
        "Path Length": result["path_length"],
        "Total Cost": result["total_cost"],
        "Execution Time": f"{result['execution_time']:.6f}",
    }


def display_search_result(title, result):
    st.subheader(title)
    if result is None:
        st.info("No result is available yet.")
        return

    if result["found"]:
        st.success(
            f"Route found with path length {result['path_length']} "
            f"and total cost {result['total_cost']}."
        )
        st.write("Route:", result["path"])
    else:
        st.warning("No route found.")

    st.write(f"Nodes explored: {result['nodes_explored']}")
    st.write(f"Execution time: {result['execution_time']:.6f} seconds")


def get_displayed_route():
    if st.session_state.astar_result and st.session_state.astar_result["found"]:
        return "A*", st.session_state.astar_result
    if st.session_state.bfs_result and st.session_state.bfs_result["found"]:
        return "BFS", st.session_state.bfs_result
    return "None", None


def build_comparison_dataframe(bfs_result, astar_result):
    return pd.DataFrame(
        [
            result_to_row("BFS", bfs_result),
            result_to_row("A*", astar_result),
        ],
        columns=[
            "Algorithm",
            "Found",
            "Nodes Explored",
            "Path Length",
            "Total Cost",
            "Execution Time",
        ],
    )


def get_comparison_analysis(bfs_result, astar_result):
    if not bfs_result["found"] and not astar_result["found"]:
        return (
            "No path was found. The current obstacle layout may block all valid "
            "routes from the warehouse to the customer."
        )

    bfs_nodes = bfs_result["nodes_explored"]
    astar_nodes = astar_result["nodes_explored"]

    if astar_nodes < bfs_nodes:
        return (
            "A* is more efficient in this run because it explores fewer nodes. "
            "It uses Manhattan Distance to prioritize cells that are closer to "
            "the goal."
        )

    if abs(astar_nodes - bfs_nodes) <= 2:
        return (
            "BFS and A* explored the same or similar number of nodes. This can "
            "happen when the obstacle layout makes both algorithms follow a "
            "similar search pattern."
        )

    return (
        "In this layout, BFS explored fewer nodes than A*. Small grids and "
        "specific obstacle positions can sometimes reduce the advantage of the "
        "heuristic."
    )


def update_tic_tac_toe_status():
    winner = check_winner(st.session_state.ttt_board)
    st.session_state.ttt_winner = winner
    st.session_state.ttt_game_over = winner is not None

    if winner == "X":
        st.session_state.ttt_status = "Human wins."
    elif winner == "O":
        st.session_state.ttt_status = "AI wins."
    elif winner == "Draw":
        st.session_state.ttt_status = "Draw."
    else:
        st.session_state.ttt_status = "Human turn."


def play_human_move(index):
    if st.session_state.ttt_game_over or st.session_state.ttt_board[index] != "":
        return

    st.session_state.ttt_board[index] = "X"
    update_tic_tac_toe_status()

    if st.session_state.ttt_game_over:
        return

    st.session_state.ttt_status = "AI thinking..."
    ai_result = find_best_move(st.session_state.ttt_board)
    ai_move = ai_result["move"]
    st.session_state.ttt_pruning_log = ai_result["log"]

    if ai_move is not None:
        st.session_state.ttt_board[ai_move] = "O"
        st.session_state.ttt_ai_last_move = ai_move

    update_tic_tac_toe_status()


def get_tic_tac_toe_status_text():
    return st.session_state.ttt_status


def legacy_render_tic_tac_toe_board():
    board = st.session_state.ttt_board

    for row in range(3):
        columns = st.columns(3)
        for col in range(3):
            index = row * 3 + col
            cell = board[index]
            label = " " if cell == "" else ("❌" if cell == "X" else "⭕")
            is_ai_last_move = index == st.session_state.ttt_ai_last_move

            with columns[col]:
                st.button(
                    label,
                    key=f"legacy_ttt_cell_{index}",
                    disabled=st.session_state.ttt_game_over or cell != "",
                    type="primary" if is_ai_last_move else "secondary",
                    use_container_width=True,
                    on_click=play_human_move,
                    args=(index,),
                )


def legacy_display_tic_tac_toe_section(is_unlocked):
    st.subheader("Mini-Game: Tic-Tac-Toe Verification")

    if is_unlocked:
        st.success(
            "Courier has reached the customer. Package verification mini-game "
            "is unlocked."
        )
    else:
        st.info(
            "Run BFS or A* until a route is found to unlock the package "
            "verification mini-game."
        )
        return

    st.write("Human player = X. AI Bot = O.")

    if st.button("Reset Mini-Game"):
        reset_tic_tac_toe()

    st.write(f"Current game status: {get_tic_tac_toe_status_text()}")

    with st.spinner("AI thinking..."):
        legacy_render_tic_tac_toe_board()

    st.subheader("Alpha-Beta Pruning Log")
    if st.session_state.ttt_pruning_log:
        st.dataframe(
            pd.DataFrame(
                st.session_state.ttt_pruning_log,
                columns=["Depth", "Alpha", "Beta", "Pruned Move", "Reason"],
            ),
            use_container_width=True,
        )
    else:
        st.info(
            "No pruning occurred in this move because the search tree was still "
            "small or no cutoff condition was reached."
        )

    st.subheader("Decision Tree Representation")
    st.code(
        """Root (MAX - AI O)
├── Move 1 (MIN - Human X)
│   ├── Response A (MAX)
│   │   └── Leaf score: 10
│   └── Response B (MAX)
│       └── Leaf score: 0
├── Move 2 (MIN - Human X)
│   ├── Response C (MAX)
│   │   └── Leaf score: -10
│   └── Response D (MAX) [PRUNED]
│       └── Cut off by Alpha-Beta"""
    )
    st.write(
        "MAX tries to maximize the AI score, while MIN tries to minimize the "
        "AI score. Alpha stores the best value for MAX so far, and beta stores "
        "the best value for MIN so far. A branch is pruned when beta <= alpha."
    )


NAV_ITEMS = [
    "Dashboard",
    "Grid Simulation",
    "Maps",
    "Algorithm Analytics",
    "Weather & Energy",
    "Tic-Tac-Toe AI",
    "Documentation",
]
NAV_WIDGET_KEY = "active_view"
NAV_PENDING_KEY = "pending_active_view"

WEATHER_LABELS = {
    "Cerah": "Clear",
    "Hujan": "Rainy",
    "Tinggi": "High",
    "Rendah": "Low",
}


def translate_weather_value(value):
    return WEATHER_LABELS.get(value, value)


def translate_weather_recommendation(weather_risk):
    if weather_risk["risk_level"] == "Tinggi":
        return "Avoid routes near obstacles or congestion-prone areas."
    return "Normal routes remain safe to use."


def render_css():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            :root {
                --bg: #08111F;
                --surface: #101A2B;
                --surface-2: #172235;
                --accent: #4DA8FF;
                --success: #2ECC71;
                --warning: #F4B942;
                --danger: #EF5350;
                --text: #F8FAFC;
                --muted: #94A3B8;
                --border: rgba(255,255,255,0.08);
            }

            html, body, [data-testid="stAppViewContainer"] {
                background: var(--bg);
                color: var(--text);
                font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }

            [data-testid="stHeader"] {
                background: rgba(8, 17, 31, 0.78);
                backdrop-filter: blur(18px);
            }

            [data-testid="stSidebar"] {
                background: #0A1424;
                border-right: 1px solid var(--border);
            }

            [data-testid="stSidebarCollapseButton"],
            [data-testid="collapsedControl"],
            [data-testid="stSidebarCollapsedControl"],
            button[aria-label="Close sidebar"],
            button[aria-label="Open sidebar"] {
                display: inline-flex !important;
                align-items: center !important;
                justify-content: center !important;
                box-sizing: border-box !important;
                color: var(--muted) !important;
                line-height: 1 !important;
                text-align: center !important;
                cursor: pointer !important;
                border: 1px solid rgba(255,255,255,0.075) !important;
                border-radius: 8px !important;
                background: rgba(16,26,43,0.46) !important;
                backdrop-filter: blur(14px);
                transition: background 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
            }

            [data-testid="stSidebarCollapseButton"]:hover,
            [data-testid="collapsedControl"]:hover,
            [data-testid="stSidebarCollapsedControl"]:hover,
            button[aria-label="Close sidebar"]:hover,
            button[aria-label="Open sidebar"]:hover {
                background: rgba(23,34,53,0.74) !important;
                border-color: rgba(77,168,255,0.24) !important;
                box-shadow: 0 14px 34px rgba(0,0,0,0.18);
            }

            [data-testid="stSidebar"] .stRadio {
                margin-top: 1rem;
                margin-bottom: 1.45rem;
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
                display: flex;
                flex-direction: column;
                gap: 0.68rem;
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] {
                position: relative;
                min-height: 2.7rem;
                padding: 0.72rem 0.95rem !important;
                border: 1px solid rgba(255,255,255,0.075);
                border-radius: 8px;
                background: rgba(16,26,43,0.46);
                backdrop-filter: blur(14px);
                cursor: pointer;
                transition: transform 160ms ease, background 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:hover {
                transform: translateY(-1px);
                background: rgba(23,34,53,0.74);
                border-color: rgba(77,168,255,0.24);
                box-shadow: 0 14px 34px rgba(0,0,0,0.18);
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked),
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:has(input:checked) {
                background: rgba(77,168,255,0.13);
                border-color: rgba(77,168,255,0.38);
                box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label input[type="radio"],
            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label [role="radio"],
            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label svg,
            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label circle,
            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label > div:first-child,
            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label > span:first-child,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] input[type="radio"],
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] [role="radio"],
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] svg,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] circle,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] > div:first-child,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] > span:first-child {
                position: absolute !important;
                opacity: 0 !important;
                visibility: hidden !important;
                width: 0 !important;
                min-width: 0 !important;
                height: 0 !important;
                margin: 0 !important;
                padding: 0 !important;
                pointer-events: none !important;
                overflow: hidden !important;
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label > div:last-child,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] > div:last-child {
                flex: 1 1 auto;
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label p,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"] p {
                color: var(--muted);
                font-size: 0.92rem;
                font-weight: 650;
                line-height: 1.25;
                margin: 0;
            }

            [data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked) p,
            [data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:has(input:checked) p {
                color: var(--text);
            }

            .block-container {
                max-width: 1240px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }

            h1, h2, h3 {
                letter-spacing: 0;
                color: var(--text);
            }

            p, li, label, .stCaption, [data-testid="stMarkdownContainer"] {
                color: var(--muted);
            }

            div[data-testid="stMetric"] {
                background: linear-gradient(180deg, rgba(23,34,53,0.96), rgba(16,26,43,0.96));
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 1rem 1.05rem;
                box-shadow: 0 18px 40px rgba(0,0,0,0.18);
            }

            div[data-testid="stMetric"] label {
                color: var(--muted) !important;
            }

            div[data-testid="stMetric"] [data-testid="stMetricValue"] {
                color: var(--text);
                font-weight: 750;
            }

            .lux-hero {
                position: relative;
                overflow: hidden;
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 2rem;
                background:
                    radial-gradient(circle at 82% 10%, rgba(77,168,255,0.20), transparent 28%),
                    linear-gradient(135deg, rgba(16,26,43,0.98), rgba(8,17,31,0.98));
                box-shadow: 0 24px 70px rgba(0,0,0,0.28);
                margin-bottom: 1.25rem;
            }

            .lux-title {
                margin: 0;
                color: var(--text);
                font-size: clamp(2rem, 5vw, 4rem);
                line-height: 1.02;
                font-weight: 800;
            }

            .lux-subtitle {
                max-width: 720px;
                margin: 0.8rem 0 0;
                color: var(--muted);
                font-size: 1.02rem;
                line-height: 1.65;
            }

            .lux-section-title {
                margin: 1.7rem 0 0.95rem;
                color: var(--text);
                font-size: 1.15rem;
                font-weight: 720;
                line-height: 1.35;
            }

            .lux-card, .lux-kpi, .lux-map-placeholder {
                background: rgba(16,26,43,0.92);
                border: 1px solid var(--border);
                border-radius: 8px;
                box-shadow: 0 18px 46px rgba(0,0,0,0.20);
                transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
            }

            .lux-card:hover, .lux-kpi:hover {
                transform: translateY(-2px);
                border-color: rgba(77,168,255,0.28);
                box-shadow: 0 24px 60px rgba(0,0,0,0.28);
            }

            .lux-card {
                padding: 1.1rem;
                min-height: 132px;
                margin-bottom: 0.85rem;
            }

            .lux-kpi {
                padding: 1rem;
                min-height: 118px;
                margin-bottom: 0.85rem;
            }

            .lux-card-title, .lux-kpi-label {
                color: var(--muted);
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
            }

            .lux-card-value, .lux-kpi-value {
                color: var(--text);
                font-size: 1.55rem;
                font-weight: 780;
                margin-top: 0.45rem;
            }

            .lux-card-copy {
                color: var(--muted);
                font-size: 0.92rem;
                line-height: 1.55;
                margin-top: 0.55rem;
            }

            .lux-badge-row {
                display: flex;
                gap: 0.5rem;
                flex-wrap: wrap;
                align-items: center;
                margin: 1rem 0 0.65rem;
            }

            .lux-badge {
                display: inline-flex;
                align-items: center;
                width: fit-content;
                border: 1px solid var(--border);
                border-radius: 999px;
                padding: 0.32rem 0.68rem;
                color: var(--text);
                background: rgba(255,255,255,0.04);
                font-size: 0.78rem;
                font-weight: 650;
            }

            .lux-badge.success { color: var(--success); border-color: rgba(46,204,113,0.28); }
            .lux-badge.warning { color: var(--warning); border-color: rgba(244,185,66,0.30); }
            .lux-badge.danger { color: var(--danger); border-color: rgba(239,83,80,0.30); }
            .lux-badge.accent { color: var(--accent); border-color: rgba(77,168,255,0.30); }

            .lux-map-placeholder {
                min-height: 420px;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 1.4rem;
                background:
                    linear-gradient(rgba(77,168,255,0.08) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(77,168,255,0.08) 1px, transparent 1px),
                    rgba(16,26,43,0.9);
                background-size: 34px 34px;
                color: var(--muted);
                text-align: center;
            }

            .lux-progress {
                height: 10px;
                overflow: hidden;
                border-radius: 999px;
                background: rgba(255,255,255,0.06);
                border: 1px solid var(--border);
            }

            .lux-progress span {
                display: block;
                height: 100%;
                border-radius: 999px;
                background: linear-gradient(90deg, var(--success), var(--accent));
            }

            .lux-grid-theme .courier-map-wrapper, .courier-map-wrapper {
                width: 100% !important;
                background: rgba(16,26,43,0.92) !important;
                border: 1px solid var(--border) !important;
                border-radius: 8px !important;
                padding: 14px !important;
            }

            .courier-grid {
                justify-content: center;
            }

            .courier-cell {
                background: #101A2B !important;
                color: var(--text) !important;
                border-color: rgba(255,255,255,0.10) !important;
                transition: transform 150ms ease, border-color 150ms ease;
            }

            .courier-cell:hover {
                transform: scale(1.04);
                border-color: rgba(77,168,255,0.48) !important;
            }

            .empty-cell { background: #101A2B !important; }
            .start-cell { background: rgba(46,204,113,0.18) !important; border-color: rgba(46,204,113,0.55) !important; }
            .goal-cell { background: rgba(244,185,66,0.18) !important; border-color: rgba(244,185,66,0.55) !important; }
            .obstacle-cell { background: rgba(239,83,80,0.18) !important; border-color: rgba(239,83,80,0.55) !important; }
            .path-cell { background: rgba(77,168,255,0.22) !important; border-color: rgba(77,168,255,0.65) !important; }
            .courier-legend { color: var(--muted) !important; }

            .stButton > button {
                border-radius: 8px;
                border: 1px solid rgba(77,168,255,0.28);
                background: rgba(77,168,255,0.12);
                color: var(--text);
                transition: transform 150ms ease, border-color 150ms ease, background 150ms ease;
                min-height: 2.65rem;
                font-weight: 650;
            }

            .stButton {
                margin-top: 0.35rem;
                margin-bottom: 0.7rem;
            }

            .stButton > button:hover {
                transform: translateY(-1px);
                border-color: rgba(77,168,255,0.70);
                background: rgba(77,168,255,0.20);
                color: var(--text);
            }

            .stButton > button[kind="primary"] {
                background: #4DA8FF;
                color: #06101E;
                border-color: #4DA8FF;
            }

            div[data-testid="stDataFrame"], div[data-testid="stTable"] {
                border: 1px solid var(--border);
                border-radius: 8px;
                overflow: hidden;
            }

            div[data-testid="stExpander"] {
                background: rgba(16,26,43,0.72);
                border: 1px solid var(--border);
                border-radius: 8px;
                margin-top: 0.85rem;
                margin-bottom: 1rem;
            }

            [data-testid="stSidebar"] hr {
                margin: 1.15rem 0 1rem;
            }

            [data-testid="stSidebar"] .stCaption {
                margin-top: 0.55rem;
                margin-bottom: 0.45rem;
            }

            [data-testid="stSidebar"] .lux-badge {
                margin: 0.16rem 0.22rem 0.16rem 0;
            }

            @media (max-width: 900px) {
                .block-container { padding-left: 1rem; padding-right: 1rem; }
                .lux-hero { padding: 1.35rem; }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def notify(message):
    if hasattr(st, "toast"):
        st.toast(message)
    else:
        st.success(message)


def rerun_app():
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()


def get_query_view():
    view = "Dashboard"
    if hasattr(st, "query_params"):
        view = st.query_params.get("view", "Dashboard")
    elif hasattr(st, "experimental_get_query_params"):
        params = st.experimental_get_query_params()
        view = params.get("view", ["Dashboard"])

    if isinstance(view, list):
        view = view[0] if view else "Dashboard"

    return view if view in NAV_ITEMS else "Dashboard"


def set_query_view(view):
    if view not in NAV_ITEMS:
        return

    st.session_state[NAV_PENDING_KEY] = view

    if hasattr(st, "query_params"):
        st.query_params["view"] = view
    elif hasattr(st, "experimental_set_query_params"):
        st.experimental_set_query_params(view=view)


def render_badge(label, tone="accent"):
    return f'<span class="lux-badge {tone}">{label}</span>'


def render_hero(title, subtitle, badges=None):
    badge_html = ""
    if badges:
        badge_html = '<div class="lux-badge-row">' + "".join(badges) + "</div>"

    st.markdown(
        f"""
        <section class="lux-hero">
            <h1 class="lux-title">{title}</h1>
            <p class="lux-subtitle">{subtitle}</p>
            {badge_html}
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label, value, detail=""):
    st.markdown(
        f"""
        <div class="lux-kpi">
            <div class="lux-kpi-label">{label}</div>
            <div class="lux-kpi-value">{value}</div>
            <div class="lux-card-copy">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card(title, value, copy):
    st.markdown(
        f"""
        <div class="lux-card">
            <div class="lux-card-title">{title}</div>
            <div class="lux-card-value">{value}</div>
            <div class="lux-card-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title):
    st.markdown(f'<div class="lux-section-title">{title}</div>', unsafe_allow_html=True)


def get_route_status(result):
    if result is None:
        return "No result is available yet", "warning"
    if result["found"]:
        return "Route found", "success"
    return "No route found", "danger"


def get_estimated_energy(weather="Cerah"):
    if st.session_state.astar_result is None:
        return None

    route_length = st.session_state.astar_result["path_length"]
    obstacle_count = len(st.session_state.obstacles)
    return predict_energy_remaining(
        route_length=route_length,
        obstacle_count=obstacle_count,
        weather=weather,
    )


def render_sidebar():
    st.sidebar.markdown("Smart Courier AI")
    st.sidebar.caption("Logistics Dashboard")

    pending_view = st.session_state.pop(NAV_PENDING_KEY, None)
    if pending_view in NAV_ITEMS:
        st.session_state[NAV_WIDGET_KEY] = pending_view
    elif st.session_state.get(NAV_WIDGET_KEY) not in NAV_ITEMS:
        st.session_state[NAV_WIDGET_KEY] = get_query_view()

    current_view = st.session_state[NAV_WIDGET_KEY]

    selected = st.sidebar.radio(
        "Navigation",
        NAV_ITEMS,
        index=NAV_ITEMS.index(current_view),
        key=NAV_WIDGET_KEY,
        label_visibility="collapsed",
    )

    if selected != current_view:
        if hasattr(st, "query_params"):
            st.query_params["view"] = selected
        elif hasattr(st, "experimental_set_query_params"):
            st.experimental_set_query_params(view=selected)

    displayed_route_name, displayed_route = get_displayed_route()
    status_text, tone = get_route_status(displayed_route)
    st.sidebar.markdown("---")
    st.sidebar.caption("System Snapshot")
    st.sidebar.markdown(
        f"""
        {render_badge("System Online", "success")}
        {render_badge(displayed_route_name, "accent")}
        {render_badge(status_text, tone)}
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption(f"Grid size: {GRID_SIZE}x{GRID_SIZE}")
    return selected


def render_dashboard():
    displayed_route_name, displayed_route = get_displayed_route()
    status_text, status_tone = get_route_status(displayed_route)
    nodes_explored = displayed_route["nodes_explored"] if displayed_route else 0
    energy = get_estimated_energy()
    energy_value = f"{energy:.2f}%" if energy is not None else "Pending"

    render_hero(
        "Smart Courier AI",
        "A premium logistics intelligence console for route search, operational risk, energy prediction, and AI verification.",
        [
            render_badge("System Online", "success"),
            render_badge("Single App Mode", "accent"),
            render_badge(status_text, status_tone),
        ],
    )

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        render_kpi("Active Algorithm", displayed_route_name, "Displayed route priority uses A* when available.")
    with kpi_cols[1]:
        render_kpi("Route Status", status_text, "Latest route result from Grid Simulation.")
    with kpi_cols[2]:
        render_kpi("Nodes Explored", nodes_explored, "Search effort from the latest displayed route.")
    with kpi_cols[3]:
        render_kpi("Estimated Energy", energy_value, "Available after an A* run.")

    render_section_title("Capabilities")
    card_cols = st.columns(3)
    with card_cols[0]:
        render_card("Route Search", "BFS + A*", "Compare breadth-first exploration with heuristic A* routing on the courier grid.")
    with card_cols[1]:
        render_card("Risk Intelligence", "Bayes", "Estimate congestion probability from the selected weather condition.")
    with card_cols[2]:
        render_card("Energy Model", "ML", "Predict remaining courier energy from route length, obstacles, and weather.")

    render_section_title("Recent Simulation Summary")
    summary_cols = st.columns(3)
    path_length = displayed_route["path_length"] if displayed_route else 0
    total_cost = displayed_route["total_cost"] if displayed_route else 0
    with summary_cols[0]:
        render_kpi("Path Length", path_length, "Number of route movements.")
    with summary_cols[1]:
        render_kpi("Total Cost", total_cost, "Movement cost from the current algorithm.")
    with summary_cols[2]:
        render_kpi("Obstacles", len(st.session_state.obstacles), "Current grid obstacle count.")

    action_cols = st.columns([1, 1, 2])
    with action_cols[0]:
        if st.button("Open Grid Simulation", use_container_width=True):
            set_query_view("Grid Simulation")
            rerun_app()
    with action_cols[1]:
        if st.button("Open Maps", use_container_width=True):
            set_query_view("Maps")
            rerun_app()


def render_grid_controls():
    with st.container():
        control_cols = st.columns(5)
        with control_cols[0]:
            start_row = st.selectbox("Start Row", range(GRID_SIZE), index=0, help="Warehouse row coordinate.")
        with control_cols[1]:
            start_col = st.selectbox("Start Col", range(GRID_SIZE), index=0, help="Warehouse column coordinate.")
        with control_cols[2]:
            goal_row = st.selectbox("Goal Row", range(GRID_SIZE), index=7, help="Customer row coordinate.")
        with control_cols[3]:
            goal_col = st.selectbox("Goal Col", range(GRID_SIZE), index=7, help="Customer column coordinate.")
        with control_cols[4]:
            weather = st.selectbox(
                "Weather",
                ["Cerah", "Hujan"],
                format_func=translate_weather_value,
                help="Weather value used by the Bayesian risk and energy modules.",
            )

    return start_row, start_col, goal_row, goal_col, weather


def run_grid_action(action, start, goal):
    if action == "obstacles":
        st.session_state.obstacles = generate_obstacles(GRID_SIZE, start, goal)
        reset_results()
        notify("Obstacles generated.")
    elif action == "bfs":
        with st.spinner("Running BFS search..."):
            st.session_state.bfs_result = bfs(
                start, goal, GRID_SIZE, st.session_state.obstacles
            )
            st.session_state.comparison = None
        notify("BFS route completed.")
    elif action == "astar":
        with st.spinner("Running A* search..."):
            st.session_state.astar_result = astar(
                start, goal, GRID_SIZE, st.session_state.obstacles
            )
            st.session_state.comparison = None
        notify("A* route completed.")
    elif action == "compare":
        with st.spinner("Comparing BFS and A*..."):
            bfs_result = bfs(start, goal, GRID_SIZE, st.session_state.obstacles)
            astar_result = astar(start, goal, GRID_SIZE, st.session_state.obstacles)
            st.session_state.bfs_result = bfs_result
            st.session_state.astar_result = astar_result
            st.session_state.comparison = build_comparison_dataframe(
                bfs_result, astar_result
            )
        notify("Algorithm comparison is ready.")
    elif action == "reset":
        st.session_state.obstacles = set()
        reset_results()
        notify("Grid reset.")


def render_route_metrics(result):
    status_text, status_tone = get_route_status(result)
    cols = st.columns(5)
    with cols[0]:
        render_kpi("Route Status", status_text, "Latest displayed result.")
    with cols[1]:
        render_kpi("Path Length", result["path_length"] if result else 0, "Movement count.")
    with cols[2]:
        render_kpi("Total Cost", result["total_cost"] if result else 0, "Accumulated route cost.")
    with cols[3]:
        render_kpi("Nodes Explored", result["nodes_explored"] if result else 0, "Search expansion count.")
    with cols[4]:
        render_kpi(
            "Execution Time",
            f"{result['execution_time']:.6f}s" if result else "0.000000s",
            "Measured by the algorithm.",
        )
    st.markdown(render_badge(status_text, status_tone), unsafe_allow_html=True)


def render_route_info_dialog():
    if hasattr(st, "dialog"):
        @st.dialog("Routing Notes")
        def route_notes():
            st.write("BFS explores level by level. A* prioritizes cells using Manhattan Distance.")
            st.write("The displayed route prefers A* when a valid A* result is available.")

        if st.button("Open Route Notes", use_container_width=True):
            route_notes()
    else:
        with st.expander("Route Notes"):
            st.write("BFS explores level by level. A* prioritizes cells using Manhattan Distance.")
            st.write("The displayed route prefers A* when a valid A* result is available.")


def render_grid_simulation():
    render_hero(
        "Grid Simulation",
        "Run courier route search on the 8x8 city grid with clean controls, live route status, and raw state visibility.",
        [render_badge("BFS", "accent"), render_badge("A*", "accent"), render_badge("Interactive Grid", "success")],
    )

    render_section_title("Control Panel")
    start_row, start_col, goal_row, goal_col, weather = render_grid_controls()
    start = (start_row, start_col)
    goal = (goal_row, goal_col)

    if start == goal:
        st.warning("Start and goal are at the same position.")

    action_cols = st.columns(5)
    actions = [
        ("Generate Obstacles", "obstacles"),
        ("Run BFS", "bfs"),
        ("Run A*", "astar"),
        ("Compare BFS vs A*", "compare"),
        ("Reset Grid", "reset"),
    ]
    for col, (label, action) in zip(action_cols, actions):
        with col:
            if st.button(label, use_container_width=True):
                run_grid_action(action, start, goal)

    displayed_route_name, displayed_route = get_displayed_route()
    path_to_render = displayed_route["path"] if displayed_route else None

    render_section_title("Route Intelligence")
    render_route_metrics(displayed_route)

    render_section_title("Courier Grid")
    st.markdown('<div class="lux-grid-theme">', unsafe_allow_html=True)
    grid_html = render_grid_html(
        GRID_SIZE,
        start,
        goal,
        st.session_state.obstacles,
        path=path_to_render,
        courier_pos=start,
    )
    st.markdown(grid_html, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    render_route_info_dialog()

    grid_data = render_grid_data(
        GRID_SIZE,
        start,
        goal,
        st.session_state.obstacles,
        path=path_to_render,
    )
    with st.expander("Raw Grid Data"):
        st.dataframe(pd.DataFrame(grid_data), use_container_width=True)
        st.caption("S = Start, G = Goal, X = Obstacle, * = Path, . = Empty road")

    with st.expander("A* Heuristic Explanation", expanded=False):
        heuristic_value = abs(start_row - goal_row) + abs(start_col - goal_col)
        st.code("h(n) = |x_current - x_goal| + |y_current - y_goal|")
        st.write(f"Start = {start}")
        st.write(f"Goal = {goal}")
        st.write(
            f"h(start) = |{start_row} - {goal_row}| + "
            f"|{start_col} - {goal_col}| = {heuristic_value}"
        )


def render_maps():
    render_hero(
        "Urban Route Intelligence",
        "A dedicated map workspace for future urban routing views. This repository snapshot does not include a map backend, so no map process runs automatically.",
        [render_badge("Maps View", "accent"), render_badge("Dashboard Map Disabled", "success")],
    )

    render_section_title("Configuration")
    config_cols = st.columns(4)
    with config_cols[0]:
        city = st.selectbox("City", ["Jakarta", "Bandung", "Surabaya", "Yogyakarta"], help="Visual selector only in this repository snapshot.")
    with config_cols[1]:
        radius = st.slider("Radius", 1, 20, 5, help="Visual routing radius control.")
    with config_cols[2]:
        weather_seed = st.number_input("Weather Seed", min_value=0, max_value=9999, value=42, help="Visual seed field for future weather zones.")
    with config_cols[3]:
        weather_zone_count = st.slider("Weather Zone Count", 1, 10, 3, help="Visual zone count for future map overlays.")

    if st.button("Load / Calculate Routes", type="primary", use_container_width=True):
        notify("Map backend is not available in this repository snapshot.")

    render_section_title("Map Container")
    st.markdown(
        f"""
        <div class="lux-map-placeholder">
            <div>
                <div class="lux-card-title">Urban Map Workspace</div>
                <div class="lux-card-value">{city}</div>
                <div class="lux-card-copy">
                    Radius {radius} km | Weather seed {weather_seed} | {weather_zone_count} weather zones.
                    No OpenStreetMap logic exists in the current app.py, so this view remains UI-only.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("Route Summary")
    summary_cols = st.columns(3)
    with summary_cols[0]:
        render_kpi("Map Route Status", "Unavailable", "No map backend is present.")
    with summary_cols[1]:
        render_kpi("Selected City", city, "Configuration is preserved visually.")
    with summary_cols[2]:
        render_kpi("Weather Zones", weather_zone_count, "No route calculation was triggered.")

    with st.expander("Diagnostics"):
        st.write("The local repository contains grid routing modules only.")
        st.write("No map module, OpenStreetMap dependency, or map route calculation function is present.")
        st.write("Per the constraints, no backend or dependency was added.")


def render_algorithm_analytics():
    render_hero(
        "Algorithm Analytics",
        "Performance analytics for BFS and A* using the actual comparison data generated in Grid Simulation.",
        [render_badge("Actual Results Only", "success")],
    )

    if st.session_state.comparison is None:
        st.info("No comparison is available yet. Run Compare BFS vs A* in Grid Simulation.")
        return

    df = st.session_state.comparison.copy()
    df["Execution Time Numeric"] = df["Execution Time"].astype(float)
    fastest = df.loc[df["Execution Time Numeric"].idxmin()]
    fewest_nodes = df.loc[df["Nodes Explored"].idxmin()]
    lowest_cost = df.loc[df["Total Cost"].idxmin()]

    comparison_cols = st.columns(3)
    with comparison_cols[0]:
        render_card("Fastest", fastest["Algorithm"], f"{fastest['Execution Time']} seconds.")
    with comparison_cols[1]:
        render_card("Fewest Nodes", fewest_nodes["Algorithm"], f"{fewest_nodes['Nodes Explored']} nodes explored.")
    with comparison_cols[2]:
        render_card("Lowest Cost", lowest_cost["Algorithm"], f"Total cost {lowest_cost['Total Cost']}.")

    st.dataframe(st.session_state.comparison, use_container_width=True)

    chart_df = df.set_index("Algorithm")[["Nodes Explored", "Path Length", "Total Cost"]]
    st.bar_chart(chart_df, use_container_width=True)

    st.markdown(
        """
        <div class="lux-badge-row">
            <span class="lux-badge success">Fastest</span>
            <span class="lux-badge accent">Fewest Nodes</span>
            <span class="lux-badge warning">Lowest Cost</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(get_comparison_analysis(st.session_state.bfs_result, st.session_state.astar_result))


def render_weather_energy():
    render_hero(
        "Weather & Energy",
        "Operational risk and remaining-energy intelligence using the existing Bayesian and ML modules.",
        [render_badge("Bayesian Weather", "accent"), render_badge("ML Energy", "success")],
    )

    weather = st.selectbox(
        "Weather Condition",
        ["Cerah", "Hujan"],
        format_func=translate_weather_value,
        help="This value is passed directly to the existing Bayesian weather and energy modules.",
    )

    weather_risk = calculate_weather_risk(weather)
    risk_level = translate_weather_value(weather_risk["risk_level"])
    risk_tone = "danger" if risk_level == "High" else "success"

    card_cols = st.columns(2)
    with card_cols[0]:
        render_section_title("Weather Intelligence")
        st.metric("Weather", translate_weather_value(weather_risk["weather"]))
        st.metric("Jam Probability", f"{weather_risk['jam_probability']:.2f}")
        st.markdown(render_badge(f"{risk_level} Risk", risk_tone), unsafe_allow_html=True)
        st.write(f"Recommendation: {translate_weather_recommendation(weather_risk)}")

    with card_cols[1]:
        render_section_title("Energy Intelligence")
        energy = get_estimated_energy(weather)
        if energy is None:
            st.info("Run A* first to calculate energy prediction.")
        else:
            st.metric("Predicted Remaining Energy", f"{energy:.2f}%")
            st.markdown(
                f"""
                <div class="lux-progress"><span style="width:{energy:.2f}%"></span></div>
                """,
                unsafe_allow_html=True,
            )
            route_length = st.session_state.astar_result["path_length"]
            obstacle_count = len(st.session_state.obstacles)
            status = "Delivery ready" if energy >= 50 else "Energy attention required"
            tone = "success" if energy >= 50 else "warning"
            st.markdown(render_badge(status, tone), unsafe_allow_html=True)
            st.write(
                f"Route length: {route_length} | Obstacles: {obstacle_count} | "
                f"Weather: {translate_weather_value(weather)}"
            )
            if not st.session_state.astar_result["found"]:
                st.warning(
                    "A* did not find a valid route, so the energy prediction uses route length 0 for this layout."
                )


def render_tic_tac_toe_board():
    board = st.session_state.ttt_board

    for row in range(3):
        columns = st.columns(3)
        for col in range(3):
            index = row * 3 + col
            cell = board[index]
            label = " " if cell == "" else cell
            is_ai_last_move = index == st.session_state.ttt_ai_last_move

            with columns[col]:
                st.button(
                    label,
                    key=f"ttt_cell_{index}",
                    disabled=st.session_state.ttt_game_over or cell != "",
                    type="primary" if is_ai_last_move else "secondary",
                    use_container_width=True,
                    on_click=play_human_move,
                    args=(index,),
                )


def display_tic_tac_toe_section(is_unlocked):
    render_hero(
        "Tic-Tac-Toe AI",
        "Package verification mini-game powered by the existing Minimax Alpha-Beta logic.",
        [render_badge("Minimax", "accent"), render_badge("Alpha-Beta", "success")],
    )

    if is_unlocked:
        st.success("Courier has reached the customer. Package verification mini-game is unlocked.")
    else:
        st.info("Run BFS or A* until a route is found to unlock the package verification mini-game.")
        return

    top_cols = st.columns([2, 1])
    with top_cols[0]:
        st.markdown(render_badge(get_tic_tac_toe_status_text(), "accent"), unsafe_allow_html=True)
        st.caption("Human player = X. AI Bot = O.")
    with top_cols[1]:
        if st.button("Reset Mini-Game", use_container_width=True):
            reset_tic_tac_toe()
            notify("Mini-game reset.")
            rerun_app()

    with st.spinner("AI thinking..."):
        render_tic_tac_toe_board()

    with st.expander("Pruning Log", expanded=False):
        if st.session_state.ttt_pruning_log:
            st.dataframe(
                pd.DataFrame(
                    st.session_state.ttt_pruning_log,
                    columns=["Depth", "Alpha", "Beta", "Pruned Move", "Reason"],
                ),
                use_container_width=True,
            )
        else:
            st.info("No pruning occurred in this move because the search tree was still small or no cutoff condition was reached.")

    with st.expander("Decision Tree Representation", expanded=False):
        st.code(
            """Root (MAX - AI O)
|-- Move 1 (MIN - Human X)
|   |-- Response A (MAX)
|   |   `-- Leaf score: 10
|   `-- Response B (MAX)
|       `-- Leaf score: 0
`-- Move 2 (MIN - Human X)
    |-- Response C (MAX)
    |   `-- Leaf score: -10
    `-- Response D (MAX) [PRUNED]
        `-- Cut off by Alpha-Beta"""
        )
        st.write(
            "MAX tries to maximize the AI score, while MIN tries to minimize the AI score. "
            "Alpha stores the best value for MAX so far, and beta stores the best value for MIN so far. "
            "A branch is pruned when beta <= alpha."
        )


def render_documentation():
    render_hero(
        "Documentation",
        "A concise reference for the state space, algorithms, uncertainty model, energy model, and verification game.",
        [render_badge("Clean Reference", "accent")],
    )

    with st.expander("State Space", expanded=True):
        state_space_rows = [
            {"Component": "Initial State", "Definition": "Courier starts at the selected warehouse coordinate."},
            {"Component": "Actions", "Definition": "Available actions are Up, Down, Left, and Right."},
            {"Component": "Transition Model", "Definition": "The courier moves one cell if the target cell is inside the grid and is not an obstacle."},
            {"Component": "Goal Test", "Definition": "Goal is reached when courier position equals the selected customer coordinate."},
            {"Component": "Path Cost", "Definition": "Each valid movement has cost 1."},
        ]
        st.table(pd.DataFrame(state_space_rows))

    with st.expander("BFS and A* Search"):
        st.write("BFS explores the grid by depth level. A* uses Manhattan Distance to prioritize promising cells.")
        st.code("h(n) = |x_current - x_goal| + |y_current - y_goal|")

    with st.expander("Bayesian Weather"):
        st.write("The weather module estimates traffic-jam probability from the selected weather condition.")

    with st.expander("ML Energy"):
        st.write("The energy module predicts remaining energy from route length, obstacle count, and weather.")

    with st.expander("Minimax Verification"):
        st.write("The Tic-Tac-Toe AI uses Minimax with Alpha-Beta pruning for package verification.")


def main():
    st.set_page_config(page_title="Smart Courier AI", layout="wide")
    initialize_state()
    render_css()

    active_view = render_sidebar()
    displayed_route_name, displayed_route = get_displayed_route()

    if active_view == "Dashboard":
        render_dashboard()
    elif active_view == "Grid Simulation":
        render_grid_simulation()
    elif active_view == "Maps":
        render_maps()
    elif active_view == "Algorithm Analytics":
        render_algorithm_analytics()
    elif active_view == "Weather & Energy":
        render_weather_energy()
    elif active_view == "Tic-Tac-Toe AI":
        display_tic_tac_toe_section(is_unlocked=displayed_route is not None)
    elif active_view == "Documentation":
        render_documentation()


if __name__ == "__main__":
    main()
