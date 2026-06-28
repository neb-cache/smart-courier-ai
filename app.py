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
        st.info("Belum ada hasil.")
        return

    if result["found"]:
        st.success(
            f"Path ditemukan dengan panjang {result['path_length']} "
            f"dan total cost {result['total_cost']}."
        )
        st.write("Path:", result["path"])
    else:
        st.warning("Path tidak ditemukan.")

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


def render_tic_tac_toe_board():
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
                    key=f"ttt_cell_{index}",
                    disabled=st.session_state.ttt_game_over or cell != "",
                    type="primary" if is_ai_last_move else "secondary",
                    use_container_width=True,
                    on_click=play_human_move,
                    args=(index,),
                )


def display_tic_tac_toe_section(is_unlocked):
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
        render_tic_tac_toe_board()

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


def main():
    st.set_page_config(page_title="Smart Courier AI", layout="wide")
    initialize_state()

    st.title("Smart Courier AI")
    st.caption(
        "Simulasi Navigasi Kurir Cerdas Berbasis BFS, A*, Bayes, ML, dan Minimax"
    )

    st.sidebar.header("Controls")
    st.sidebar.write(f"Grid size: {GRID_SIZE}x{GRID_SIZE}")

    start_row = st.sidebar.selectbox("Start Row", range(GRID_SIZE), index=0)
    start_col = st.sidebar.selectbox("Start Col", range(GRID_SIZE), index=0)
    goal_row = st.sidebar.selectbox("Goal Row", range(GRID_SIZE), index=7)
    goal_col = st.sidebar.selectbox("Goal Col", range(GRID_SIZE), index=7)
    weather = st.sidebar.selectbox("Weather", ["Cerah", "Hujan"])

    start = (start_row, start_col)
    goal = (goal_row, goal_col)

    if start == goal:
        st.sidebar.warning("Start dan goal berada di posisi yang sama.")

    if st.sidebar.button("Generate Obstacles"):
        st.session_state.obstacles = generate_obstacles(GRID_SIZE, start, goal)
        reset_results()

    if st.sidebar.button("Run BFS"):
        st.session_state.bfs_result = bfs(
            start, goal, GRID_SIZE, st.session_state.obstacles
        )
        st.session_state.comparison = None

    if st.sidebar.button("Run A*"):
        st.session_state.astar_result = astar(
            start, goal, GRID_SIZE, st.session_state.obstacles
        )
        st.session_state.comparison = None

    if st.sidebar.button("Compare BFS vs A*"):
        bfs_result = bfs(start, goal, GRID_SIZE, st.session_state.obstacles)
        astar_result = astar(start, goal, GRID_SIZE, st.session_state.obstacles)
        st.session_state.bfs_result = bfs_result
        st.session_state.astar_result = astar_result
        st.session_state.comparison = build_comparison_dataframe(
            bfs_result, astar_result
        )

    if st.sidebar.button("Reset Grid"):
        st.session_state.obstacles = set()
        reset_results()

    displayed_route_name, displayed_route = get_displayed_route()
    path_to_render = displayed_route["path"] if displayed_route else None

    st.subheader("Courier Grid")
    if displayed_route:
        st.markdown(
            (
                f"**Current displayed route:** {displayed_route_name} | "
                f"**Path length:** {displayed_route['path_length']} | "
                f"**Total cost:** {displayed_route['total_cost']} | "
                f"**Nodes explored:** {displayed_route['nodes_explored']}"
            )
        )
    else:
        st.markdown(
            "**Current displayed route:** None | **Path length:** 0 | "
            "**Total cost:** 0 | **Nodes explored:** 0"
        )

    grid_html = render_grid_html(
        GRID_SIZE,
        start,
        goal,
        st.session_state.obstacles,
        path=path_to_render,
        courier_pos=start,
    )
    st.markdown(grid_html, unsafe_allow_html=True)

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

    st.subheader("A* Heuristic Explanation")
    heuristic_value = abs(start_row - goal_row) + abs(start_col - goal_col)
    st.code("h(n) = |x_current - x_goal| + |y_current - y_goal|")
    st.write(f"Start = {start}")
    st.write(f"Goal = {goal}")
    st.write(
        f"h(start) = |{start_row} - {goal_row}| + "
        f"|{start_col} - {goal_col}| = {heuristic_value}"
    )

    st.subheader("Documentation / State Space")
    state_space_rows = [
        {
            "Component": "Initial State",
            "Definition": f"Courier starts at warehouse coordinate {start}.",
        },
        {
            "Component": "Actions",
            "Definition": "Available actions are Up, Down, Left, and Right.",
        },
        {
            "Component": "Transition Model",
            "Definition": (
                "The courier moves one cell if the target cell is inside the "
                "grid and is not an obstacle."
            ),
        },
        {
            "Component": "Goal Test",
            "Definition": f"Goal is reached when courier position equals {goal}.",
        },
        {
            "Component": "Path Cost",
            "Definition": "Each valid movement has cost 1.",
        },
    ]
    st.table(pd.DataFrame(state_space_rows))

    col1, col2 = st.columns(2)
    with col1:
        display_search_result("BFS Result", st.session_state.bfs_result)
    with col2:
        display_search_result("A* Result", st.session_state.astar_result)

    st.subheader("Algorithm Performance Comparison")
    if st.session_state.comparison is not None:
        st.dataframe(st.session_state.comparison, use_container_width=True)
        st.write(
            get_comparison_analysis(
                st.session_state.bfs_result,
                st.session_state.astar_result,
            )
        )
    else:
        st.info("Klik Compare BFS vs A* untuk melihat tabel perbandingan.")

    st.subheader("Weather Risk Analysis")
    weather_risk = calculate_weather_risk(weather)
    weather_col1, weather_col2, weather_col3 = st.columns(3)
    weather_col1.metric("Weather", weather_risk["weather"])
    weather_col2.metric(
        f"P(Macet | {weather_risk['weather']})",
        f"{weather_risk['jam_probability']:.2f}",
    )
    weather_col3.metric("Risk Level", weather_risk["risk_level"])
    st.write(f"Recommendation: {weather_risk['recommendation']}")

    st.subheader("Energy Prediction")
    if st.session_state.astar_result is None:
        st.info("Run A* first to calculate energy prediction.")
    else:
        route_length = st.session_state.astar_result["path_length"]
        obstacle_count = len(st.session_state.obstacles)
        energy = predict_energy_remaining(
            route_length=route_length,
            obstacle_count=obstacle_count,
            weather=weather,
        )
        st.metric("Predicted Remaining Energy", f"{energy:.2f}%")
        st.write(
            f"Route length: {route_length} | Obstacles: {obstacle_count} | "
            f"Weather: {weather}"
        )
        if not st.session_state.astar_result["found"]:
            st.warning(
                "A* did not find a valid path, so the energy prediction uses "
                "route length 0 for this layout."
            )

    display_tic_tac_toe_section(is_unlocked=displayed_route is not None)


if __name__ == "__main__":
    main()
