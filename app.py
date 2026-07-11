from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from algorithms.astar import astar, astar_weather_aware, manhattan_distance
from algorithms.bfs import bfs
from algorithms.minimax import check_winner, find_best_move
from modules.bayes_weather import calculate_weather_risk
from modules.energy_ml import (
    predict_energy_remaining,
    predict_neural_energy_remaining,
)
from modules.grid_utils import generate_obstacles, render_grid_data, render_grid_html
from modules.map_visualization import (
    CITY_CENTERS,
    DEFAULT_CITY,
    build_base_map,
    build_routed_map,
)
from modules.presentation_deck import render_presentation_deck
from modules.road_network import (
    apply_weather_risk_to_graph,
    build_route_explanation,
    calculate_shortest_road_route,
    calculate_weather_aware_road_route,
    clear_road_route_state,
    coordinate_bounds,
    create_route_fingerprint,
    get_route_segment_details,
    haversine_m,
    load_street_graph,
    merge_consecutive_same_roads,
    persist_road_route_state,
    road_route_state_is_current,
    route_summary_row,
    route_gdf_to_latlon,
    route_to_gdf_safe,
    snap_to_nearest_node,
    validate_folium_route_coordinates,
    validate_route_geometry,
)
from modules.weather_zones import (
    WEATHER_PROFILES,
    generate_weather_zones,
    render_weather_cost_grid,
    weather_cost_matrix,
)


GRID_SIZE = 8


def initialize_state():
    defaults = {
        "obstacles": set(),
        "bfs_result": None,
        "astar_result": None,
        "weather_astar_result": None,
        "comparison": None,
        "weather_zones": [],
        "weather_costs": {},
        "road_graph": None,
        "weighted_road_graph": None,
        "shortest_road_route": None,
        "weather_road_route": None,
        "shortest_road_segments": [],
        "weather_road_segments": [],
        "road_route_explanation": None,
        "road_route_error": None,
        "road_route_fingerprint": None,
        "road_routes_ready": False,
        "road_shortest_route": None,
        "road_weather_route": None,
        "road_route_summary": None,
        "road_segment_details": [],
        "road_route_comparison_df": None,
        "road_weather_zones": [],
        "road_graph_meta": {},
        "road_map_last_rendered_at": None,
        "road_route_diagnostics": {},
        "road_route_valid": False,
        "road_summary_rows": [],
        "selected_city": DEFAULT_CITY,
        "ttt_board": [""] * 9,
        "ttt_game_over": False,
        "ttt_winner": None,
        "ttt_pruning_log": [],
        "ttt_ai_last_move": None,
        "ttt_status": "Human turn.",
        "last_start_goal": None,
        "presentation_slide": 1,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_results():
    st.session_state.bfs_result = None
    st.session_state.astar_result = None
    st.session_state.weather_astar_result = None
    st.session_state.comparison = None


def reset_tic_tac_toe():
    st.session_state.ttt_board = [""] * 9
    st.session_state.ttt_game_over = False
    st.session_state.ttt_winner = None
    st.session_state.ttt_pruning_log = []
    st.session_state.ttt_ai_last_move = None
    st.session_state.ttt_status = "Human turn."


def reset_road_routes(message=None):
    clear_road_route_state(st.session_state, message=message)
    st.session_state.road_graph = None
    st.session_state.weighted_road_graph = None
    st.session_state.shortest_road_route = None
    st.session_state.weather_road_route = None
    st.session_state.shortest_road_segments = []
    st.session_state.weather_road_segments = []
    st.session_state.road_route_valid = False
    st.session_state.road_summary_rows = []


def format_road_rows(rows):
    formatted = []
    for row in rows:
        formatted.append(
            {
                "Sequence": row["Sequence"],
                "Road Name": row["Road Name"],
                "Road Type": row["Road Type"],
                "Distance": f"{row['Distance']:.0f} m",
                "Estimated Time": f"{row['Estimated Time']:.0f} s",
                "Weather Condition": row["Weather Condition"],
                "Rain Risk": f"{row['Rain Risk']:.0%}",
                "Traffic Risk": f"{row['Traffic Risk']:.0%}",
                "Segment Cost": f"{row['Segment Cost']:.1f}",
                "Reason": row["Reason"],
            }
        )
    return formatted


def result_to_row(algorithm_name, result):
    movement_cost = result.get("movement_cost", result["path_length"])
    weather_risk_cost = result.get("weather_risk_cost", 0)
    return {
        "Algorithm": algorithm_name,
        "Found": result["found"],
        "Nodes Explored": result["nodes_explored"],
        "Path Length": result["path_length"],
        "Movement Cost": movement_cost,
        "Weather Risk Cost": weather_risk_cost,
        "Total Cost": result["total_cost"],
        "Execution Time": f"{result['execution_time']:.6f}",
    }


def build_comparison_dataframe(bfs_result, astar_result, weather_astar_result=None):
    rows = [result_to_row("BFS", bfs_result), result_to_row("Standard A*", astar_result)]
    if weather_astar_result is not None:
        rows.append(result_to_row("Weather-Aware A*", weather_astar_result))

    return pd.DataFrame(
        rows,
        columns=[
            "Algorithm",
            "Found",
            "Nodes Explored",
            "Path Length",
            "Movement Cost",
            "Weather Risk Cost",
            "Total Cost",
            "Execution Time",
        ],
    )


def get_comparison_analysis(bfs_result, astar_result):
    if not bfs_result["found"] and not astar_result["found"]:
        return (
            "No path was found. The current obstacle layout may block every "
            "valid route from the warehouse to the customer."
        )

    bfs_nodes = bfs_result["nodes_explored"]
    astar_nodes = astar_result["nodes_explored"]
    same_path_length = bfs_result["path_length"] == astar_result["path_length"]

    if astar_nodes < bfs_nodes:
        analysis = (
            "A* explored fewer nodes because Manhattan Distance prioritizes "
            "positions that look closer to the goal."
        )
    elif abs(astar_nodes - bfs_nodes) <= 2:
        analysis = (
            "BFS and A* explored a similar number of nodes. On a small grid, "
            "the obstacle layout can reduce the practical advantage of the heuristic."
        )
    else:
        analysis = (
            "BFS explored fewer nodes in this specific layout. Small search "
            "spaces and obstacle ordering can sometimes reduce A*'s advantage."
        )

    if same_path_length and bfs_result["found"] and astar_result["found"]:
        analysis += (
            " Both algorithms found routes with the same path length, but they "
            "can still differ in explored nodes and execution time because they "
            "choose frontier nodes differently."
        )

    return analysis


def get_three_way_comparison_analysis(bfs_result, astar_result, weather_astar_result):
    if not bfs_result["found"] and not astar_result["found"] and not weather_astar_result["found"]:
        return "No path was found. Obstacles block every valid route."

    return (
        "BFS prioritizes the shortest step count without heuristic guidance. "
        "Standard A* uses Manhattan Distance to prioritize promising nodes. "
        "Weather-Aware A* may choose a longer route if it reduces weather risk "
        "and total cost. Results are calculated from the same 8x8 grid state."
    )


def get_displayed_route():
    if (
        st.session_state.weather_astar_result
        and st.session_state.weather_astar_result["found"]
    ):
        return "Weather-Aware A*", st.session_state.weather_astar_result
    if st.session_state.astar_result and st.session_state.astar_result["found"]:
        return "A*", st.session_state.astar_result
    if st.session_state.bfs_result and st.session_state.bfs_result["found"]:
        return "BFS", st.session_state.bfs_result
    return "None", None


def display_search_result(title, result):
    st.subheader(title)
    if result is None:
        st.info("Belum ada hasil.")
        return

    if result["found"]:
        st.success(
            f"Path ditemukan. Path length: {result['path_length']}, "
            f"total cost: {result['total_cost']}."
        )
        st.write("Path:", result["path"])
    else:
        st.warning("Path tidak ditemukan. Obstacle mungkin memblokir semua rute.")

    st.write(f"Nodes explored: {result['nodes_explored']}")
    st.write(f"Execution time: {result['execution_time']:.6f} seconds")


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
    board = st.session_state.ttt_board
    if st.session_state.ttt_game_over or board[index] != "":
        return

    board[index] = "X"
    update_tic_tac_toe_status()
    if st.session_state.ttt_game_over:
        return

    st.session_state.ttt_status = "AI thinking..."
    ai_result = find_best_move(board)
    ai_move = ai_result["move"]
    st.session_state.ttt_pruning_log = ai_result["log"]

    if ai_move is not None and board[ai_move] == "":
        board[ai_move] = "O"
        st.session_state.ttt_ai_last_move = ai_move

    update_tic_tac_toe_status()


def render_tic_tac_toe_board():
    board = st.session_state.ttt_board
    for row in range(3):
        columns = st.columns(3)
        for col in range(3):
            index = row * 3 + col
            cell = board[index]
            label = " " if cell == "" else ("\u274c" if cell == "X" else "\u2b55")
            is_ai_last_move = index == st.session_state.ttt_ai_last_move
            with columns[col]:
                st.button(
                    label,
                    key=f"ttt_cell_{index}",
                    disabled=st.session_state.ttt_game_over or cell != "",
                    type="primary" if is_ai_last_move else "secondary",
                    width="stretch",
                    on_click=play_human_move,
                    args=(index,),
                )


def display_tic_tac_toe_section(is_unlocked):
    st.subheader("Mini-Game: Tic-Tac-Toe Verification")

    if not is_unlocked:
        st.info(
            "Run BFS or A* until a route is found to unlock the package "
            "verification mini-game."
        )
        return

    st.success(
        "Courier has reached the customer. Package verification mini-game is unlocked."
    )
    st.write("Human player = X. AI Bot = O. Human moves first.")

    if st.button("Reset Mini-Game", key="reset_ttt"):
        reset_tic_tac_toe()

    st.metric("Current Game Status", st.session_state.ttt_status)
    render_tic_tac_toe_board()

    st.subheader("Alpha-Beta Pruning Log")
    if st.session_state.ttt_pruning_log:
        st.dataframe(
            pd.DataFrame(
                st.session_state.ttt_pruning_log,
                columns=[
                    "Depth",
                    "Alpha",
                    "Beta",
                    "Pruned Move",
                    "Player Type",
                    "Reason",
                ],
            ),
            width="stretch",
        )
    else:
        st.info("No pruning occurred in this move because no cutoff condition was reached.")

    st.write(
        "Alpha is the best value currently guaranteed for MAX. Beta is the best "
        "value currently guaranteed for MIN. Pruning happens when beta <= alpha "
        "because the pruned branches cannot improve the current decision."
    )

    st.subheader("Decision Tree Representation")
    st.caption("Educational Alpha-Beta Example")
    st.code(
        """Root (MAX - AI O), alpha = -inf, beta = inf
|-- Move A (MIN - Human X)
|   |-- Response A1 (MAX)
|   |   |-- Leaf scores: 3, 5 -> MAX returns 5
|   |-- Response A2 (MAX)
|       |-- Leaf scores: 2, 4 -> MAX returns 4
|   MIN returns 4, so root alpha becomes 4
|-- Move B (MIN - Human X)
|   |-- Response B1 (MAX)
|   |   |-- Leaf scores: 1, 3 -> MAX returns 3
|   MIN beta becomes 3
|   beta <= alpha because 3 <= 4
|   |-- Response B2 (MAX) [PRUNED]
|       |-- Cut off by Alpha-Beta
Optimal root value = 4
Pruned branch = Response B2 under Move B"""
    )
    st.write(
        "MAX tries to maximize the AI score. MIN tries to minimize the AI score. "
        "After Move A gives MAX a guaranteed value of 4, Move B can be stopped "
        "once MIN finds beta = 3, because that branch can no longer beat alpha = 4."
    )


def state_space_dataframe(start, goal):
    return pd.DataFrame(
        [
            {
                "Component": "Initial State",
                "Definition": f"The courier starts at warehouse coordinate {start}.",
            },
            {
                "Component": "Actions",
                "Definition": "Available actions are Up, Down, Left, and Right.",
            },
            {
                "Component": "Transition Model",
                "Definition": (
                    "Move one cell if the destination remains inside the grid "
                    "and is not an obstacle."
                ),
            },
            {
                "Component": "Goal Test",
                "Definition": f"The goal is reached when current_position == {goal}.",
            },
            {
                "Component": "Path Cost",
                "Definition": "Base movement cost is 1 per movement. Weather risk is displayed separately.",
            },
        ]
    )


def technical_dictionary_entries():
    return [
        ("Konsep Pencarian", "State Space", "Ruang semua kemungkinan posisi kurir. Di aplikasi ini, state space utama adalah grid 8x8."),
        ("Konsep Pencarian", "State", "Satu kondisi tertentu, misalnya kurir sedang berada di baris 2 kolom 3."),
        ("Konsep Pencarian", "Initial State", "Kondisi awal. Di sini artinya posisi gudang atau titik mulai kurir."),
        ("Konsep Pencarian", "Goal State", "Kondisi tujuan. Di sini artinya posisi customer yang harus dicapai."),
        ("Konsep Pencarian", "Action", "Aksi yang boleh dilakukan kurir, seperti naik, turun, kiri, atau kanan di grid."),
        ("Konsep Pencarian", "Transition Model", "Aturan perubahan posisi setelah aksi dilakukan. Contoh: dari (0, 0) bergerak kanan menjadi (0, 1)."),
        ("Konsep Pencarian", "Goal Test", "Pengecekan apakah posisi kurir sudah sama dengan posisi customer."),
        ("Konsep Pencarian", "Path", "Urutan posisi yang dilewati kurir dari gudang sampai customer."),
        ("Konsep Pencarian", "Path Length", "Jumlah langkah dalam rute grid. Ini bukan jarak meter di jalan asli."),
        ("Konsep Pencarian", "Path Cost", "Total biaya rute. Bisa berupa jumlah langkah, atau langkah ditambah risiko cuaca."),
        ("Konsep Pencarian", "Node", "Titik yang bisa dikunjungi. Pada grid berarti sel; pada peta jalan berarti simpang atau titik jalan."),
        ("Konsep Pencarian", "Edge", "Hubungan antar node. Pada peta jalan, edge berarti segmen jalan."),
        ("Konsep Pencarian", "Nodes Explored", "Jumlah titik yang diperiksa algoritma sebelum menemukan rute."),
        ("Algoritma Grid", "BFS", "Breadth-First Search. Cara mencari rute dengan mencoba posisi terdekat dulu secara merata."),
        ("Algoritma Grid", "A*", "Algoritma pencarian yang memakai perkiraan jarak ke tujuan agar pencarian lebih terarah."),
        ("Algoritma Grid", "Heuristic", "Perkiraan bantuan untuk memilih arah yang terlihat lebih dekat ke tujuan."),
        ("Algoritma Grid", "Manhattan Distance", "Perkiraan jarak grid dengan menghitung beda baris dan beda kolom."),
        ("Biaya Rute", "Movement Cost", "Biaya dasar karena kurir bergerak dari satu sel ke sel lain."),
        ("Biaya Rute", "Weather Penalty", "Tambahan biaya simulasi karena cuaca dianggap memperlambat atau membuat rute lebih berisiko."),
        ("Biaya Rute", "Traffic Penalty", "Tambahan biaya simulasi karena peluang macet."),
        ("Biaya Rute", "Weighted Cost", "Total biaya yang sudah diberi bobot risiko, bukan hanya jarak terpendek."),
        ("Biaya Rute", "Shortest Route", "Rute dengan jarak paling pendek. Ini belum tentu paling aman atau paling direkomendasikan."),
        ("Biaya Rute", "Recommended Route", "Rute yang dipilih karena total biaya berbobotnya lebih baik untuk kondisi simulasi saat ini."),
        ("Biaya Rute", "Weather-Aware Route", "Rute yang mempertimbangkan risiko cuaca dan macet, bukan hanya jarak."),
        ("Cuaca dan Probabilitas", "Weather Zone", "Area lingkaran simulasi pada peta yang punya kondisi cuaca dan risiko tertentu."),
        ("Cuaca dan Probabilitas", "Rain Exposure", "Seberapa banyak rute melewati area hujan dalam simulasi."),
        ("Cuaca dan Probabilitas", "Traffic Probability", "Peluang macet berdasarkan kondisi cuaca simulasi."),
        ("Cuaca dan Probabilitas", "P(Traffic | Weather)", "Peluang macet jika cuaca tertentu terjadi."),
        ("Cuaca dan Probabilitas", "Bayesian Probability", "Cara menghitung peluang berdasarkan informasi yang sudah diketahui."),
        ("Peta Jalan", "OpenStreetMap", "Peta terbuka dari komunitas yang dipakai sebagai sumber jalan."),
        ("Peta Jalan", "OSMnx", "Library Python untuk mengambil dan memakai data jalan dari OpenStreetMap."),
        ("Peta Jalan", "NetworkX", "Library Python untuk memodelkan jalan sebagai graph berisi node dan edge."),
        ("Peta Jalan", "Folium", "Library Python untuk menampilkan peta Leaflet di halaman web."),
        ("Peta Jalan", "Road Graph", "Model jalan sebagai kumpulan titik jalan dan segmen jalan."),
        ("Peta Jalan", "Snap to Nearest Road", "Menempelkan titik start/goal ke jalan terdekat agar bisa dihitung di jaringan jalan asli."),
        ("Peta Jalan", "Route Geometry", "Daftar koordinat lintang dan bujur yang membentuk garis rute di peta."),
        ("Peta Jalan", "Layer", "Lapisan tampilan peta, misalnya rute biru, rute ungu, marker, atau zona cuaca."),
        ("Peta Jalan", "Route Segment", "Satu potongan jalan yang menjadi bagian dari rute."),
        ("Waktu", "Estimated Time", "Perkiraan waktu perjalanan di jalan, dihitung dari panjang jalan dan asumsi kecepatan."),
        ("Waktu", "Execution Time", "Waktu komputer menjalankan algoritma. Ini bukan waktu perjalanan kurir."),
        ("Prediksi Energi", "Machine Learning", "Metode komputer yang belajar pola dari data untuk membuat prediksi."),
        ("Prediksi Energi", "Synthetic Data", "Data buatan untuk edukasi. Ini bukan data operasional kurir asli."),
        ("Prediksi Energi", "Linear Regression", "Model prediksi sederhana yang memakai hubungan garis lurus antar angka."),
        ("Prediksi Energi", "Neural Network", "Model prediksi yang meniru lapisan pemrosesan sederhana seperti jaringan saraf buatan."),
        ("Prediksi Energi", "MLPRegressor", "Jenis neural network kecil untuk memprediksi angka, misalnya sisa energi."),
        ("Mini-Game AI", "Minimax", "Algoritma game yang mencoba memilih langkah terbaik dengan melihat kemungkinan balasan lawan."),
        ("Mini-Game AI", "MAX Player", "Pemain yang mencoba membuat skor AI setinggi mungkin."),
        ("Mini-Game AI", "MIN Player", "Pemain lawan yang mencoba membuat skor AI serendah mungkin."),
        ("Mini-Game AI", "Alpha-Beta Pruning", "Teknik memotong cabang pencarian game yang tidak lagi perlu diperiksa."),
        ("Mini-Game AI", "Alpha", "Nilai terbaik sementara untuk pemain MAX."),
        ("Mini-Game AI", "Beta", "Nilai terbaik sementara untuk pemain MIN."),
        ("Mini-Game AI", "Pruned Branch", "Cabang keputusan yang dihentikan karena tidak akan mengubah hasil terbaik."),
        ("Streamlit", "Session State", "Tempat Streamlit menyimpan data sementara agar hasil tetap ada setelah halaman rerun."),
        ("Streamlit", "Cache", "Penyimpanan hasil sementara agar proses berat tidak selalu dihitung ulang."),
        ("Streamlit", "Rerun", "Saat Streamlit menjalankan ulang script setelah pengguna menekan tombol atau mengubah input."),
    ]


def render_documentation_tab(start, goal, weather, selected_city, route_found):
    st.subheader("Documentation and Ethics")
    st.caption(
        "Dokumentasi ini memakai istilah Inggris karena sesuai materi AI, "
        "tetapi setiap istilah diberi penjelasan Bahasa Indonesia yang sederhana."
    )

    with st.expander("1. Quick Start Guide", expanded=True):
        st.markdown(
            """
1. Pilih `Start Row` dan `Start Col` untuk menentukan posisi gudang.
2. Pilih `Goal Row` dan `Goal Col` untuk menentukan posisi customer.
3. Klik `Generate Obstacles` jika ingin membuat rintangan pada grid 8x8.
4. Klik `Run BFS`, `Run A*`, atau `Run Weather-Aware A*` untuk mencari rute pada grid.
5. Buka tab `Interactive City Map`, lalu klik `Generate Weather` untuk membuat zona cuaca simulasi.
6. Klik `Load / Calculate Real Road Routes` untuk menghitung rute pada jaringan jalan OpenStreetMap.
7. Baca tabel hasil untuk melihat beda rute grid, rute jalan asli, waktu eksekusi, dan estimasi waktu perjalanan.
8. Jika ingin mulai ulang, klik `Reset Grid`.
"""
        )
        st.caption("What should I click? / Tombol apa yang sebaiknya ditekan?")
        st.table(
            pd.DataFrame(
                [
                    {"Tujuan": "Cari rute grid paling sederhana", "Klik": "Run BFS"},
                    {"Tujuan": "Cari rute grid lebih terarah", "Klik": "Run A*"},
                    {"Tujuan": "Cari rute grid yang mempertimbangkan cuaca", "Klik": "Run Weather-Aware A*"},
                    {"Tujuan": "Bandingkan performa algoritma", "Klik": "Compare BFS, A* & Weather-Aware A*"},
                    {"Tujuan": "Lihat rute pada jalan asli", "Klik": "Load / Calculate Real Road Routes"},
                    {"Tujuan": "Ulangi simulasi dari awal", "Klik": "Reset Grid"},
                ]
            )
        )

    with st.expander("2. Function of Every Sidebar Control and Button"):
        controls = [
            ("Start Row", "Memilih baris awal gudang pada grid 8x8."),
            ("Start Col", "Memilih kolom awal gudang pada grid 8x8."),
            ("Goal Row", "Memilih baris tujuan customer pada grid 8x8."),
            ("Goal Col", "Memilih kolom tujuan customer pada grid 8x8."),
            ("Weather", "Memilih cuaca sederhana untuk analisis probabilitas dan prediksi energi."),
            ("Simulated City Center", "Memilih kota pusat simulasi peta jalan. Ini bukan pelacakan lokasi asli."),
            ("Generate Obstacles", "Membuat rintangan acak pada grid agar rute tidak selalu lurus."),
            ("Run BFS", "Menjalankan BFS, yaitu pencarian rute grid yang mengecek posisi terdekat dulu."),
            ("Run A*", "Menjalankan A*, yaitu pencarian rute grid yang memakai perkiraan jarak ke tujuan."),
            ("Run Weather-Aware A*", "Menjalankan A* versi cuaca, yaitu rute grid dengan tambahan risiko cuaca."),
            ("Compare BFS, A*, and Weather-Aware A*", "Membandingkan hasil tiga algoritma dalam satu tabel."),
            ("Generate Weather", "Membuat zona cuaca simulasi pada peta jalan."),
            ("Weather Seed", "Angka pengatur pola acak. Seed yang sama menghasilkan pola cuaca yang sama."),
            ("Number of Weather Zones", "Jumlah lingkaran zona cuaca yang dibuat di peta."),
            ("Road Network Radius", "Jarak radius pengambilan jaringan jalan dari pusat kota, dalam meter."),
            ("Load / Calculate Real Road Routes", "Mengambil jaringan jalan dan menghitung rute jalan asli."),
            ("Reset Grid", "Menghapus rintangan dan hasil algoritma agar simulasi mulai ulang."),
        ]
        st.dataframe(
            pd.DataFrame(controls, columns=["Control / Button", "Fungsi sederhana"]),
            width="stretch",
        )

    with st.expander("3. Technical Dictionary", expanded=True):
        query = st.text_input("Cari istilah teknis", key="technical_dictionary_search")
        entries = technical_dictionary_entries()
        if query:
            lowered_query = query.lower()
            entries = [
                entry
                for entry in entries
                if lowered_query in entry[1].lower() or lowered_query in entry[2].lower()
            ]
        dictionary_df = pd.DataFrame(entries, columns=["Kategori", "English Term", "Penjelasan Indonesia"])
        st.dataframe(dictionary_df, width="stretch")
        st.code("Manhattan Distance = |x_current - x_goal| + |y_current - y_goal|")
        st.code("P(Traffic | Weather) = peluang macet jika kondisi cuaca tertentu terjadi")
        st.code("Weighted Cost = Movement Cost + Weather Penalty + Traffic Penalty")

    with st.expander("4. How to Read Algorithm Results"):
        st.markdown(
            """
- `Found` berarti apakah algoritma menemukan rute.
- `Path Length` berarti jumlah langkah pada grid, bukan meter di jalan asli.
- `Total Cost` berarti biaya total rute. Pada Weather-Aware A*, biaya bisa naik karena risiko cuaca.
- `Nodes Explored` berarti jumlah titik yang diperiksa komputer.
- `Execution Time` berarti waktu komputer menjalankan algoritma, biasanya dalam detik kecil.
- `Execution Time` berbeda dari `Estimated Time`. Execution Time adalah waktu proses komputer; Estimated Time adalah perkiraan waktu perjalanan kurir.
"""
        )

    with st.expander("5. How to Read Road-Map Results"):
        st.markdown(
            f"""
- `Grid route` adalah rute pada grid 8x8 dari `{start}` ke `{goal}`.
- `Real road-network route` adalah rute pada jaringan jalan OpenStreetMap di kota `{selected_city}`.
- `Shortest Route` adalah rute jalan dengan jarak paling pendek.
- `Recommended Route` adalah rute yang disarankan karena total weighted cost lebih baik.
- `Weather-Aware Route` mempertimbangkan zona cuaca simulasi, traffic probability, dan penalty.
- Garis biru menunjukkan shortest road route.
- Garis ungu menunjukkan weather-aware atau recommended road route.
- Data cuaca dan energi adalah simulasi, bukan real-time.
"""
        )
        st.info(
            "Jika shortest route dan recommended route berbeda, artinya rute yang sedikit lebih panjang "
            "bisa dipilih karena risiko cuaca atau macetnya lebih rendah."
        )

    with st.expander("6. Limitations"):
        st.markdown(
            """
- Aplikasi ini adalah simulasi edukasi, bukan sistem navigasi produksi.
- Cuaca, traffic probability, dan synthetic data adalah data buatan.
- OpenStreetMap bisa tidak lengkap di beberapa area.
- Estimated time memakai asumsi kecepatan sederhana, bukan kondisi lalu lintas real-time.
- Machine Learning dan Neural Network memakai data sintetis, jadi hasilnya tidak boleh dianggap prediksi operasional nyata.
- Real road-network route berbeda dari grid route; hasil grid tidak selalu sama dengan jalan asli.
- Session State hanya menyimpan data sementara selama aplikasi berjalan.
"""
        )

    with st.expander("7. Ethical Impact"):
        st.markdown(
            """
- Privasi lokasi customer harus dijaga karena data rute dapat mengungkap pola aktivitas.
- Rekomendasi rute yang salah bisa menyebabkan keterlambatan atau risiko keselamatan.
- Data sintetis dapat bias karena tidak mewakili semua kondisi kota dan kurir.
- Sistem AI sebaiknya membantu manusia, bukan menggantikan penilaian manusia sepenuhnya.
- Pengguna harus tahu bahwa hasil aplikasi ini bersifat simulasi.
- Aplikasi ini tidak boleh dipakai untuk keadaan darurat atau keputusan logistik nyata tanpa validasi tambahan.
"""
        )

    with st.expander("State Space Formal untuk Presentasi"):
        st.table(state_space_dataframe(start, goal))

    with st.expander("Capstone Assessment Evidence"):
        evidence_items = [
            "State Space Modeling",
            "BFS",
            "A*",
            "Weather-Aware A*",
            "Manhattan Distance",
            "Performance Comparison",
            "Bayesian Probability",
            "Interactive OpenStreetMap",
            "Weather Risk Matrix",
            "Machine Learning",
            "Neural Network",
            "Minimax",
            "Alpha-Beta Pruning",
            "Ethical Analysis",
            "GitHub Ready",
            "Streamlit Deployment Ready",
        ]
        st.table(pd.DataFrame({"Requirement": evidence_items, "Status": ["Completed"] * len(evidence_items)}))
        st.write(
            "Mini-game verification saat ini "
            + ("sudah terbuka karena rute ditemukan." if route_found else "belum terbuka karena rute belum ditemukan.")
        )


def format_result_summary(result):
    if result is None:
        return "Not run"
    if not result["found"]:
        return f"Not found, explored {result['nodes_explored']} nodes"
    return f"Found length {result['path_length']}, explored {result['nodes_explored']} nodes"


def presentation_slides():
    return [
        {
            "title": "Smart Courier AI",
            "subtitle": "Intelligent Courier Navigation with BFS, A*, Weather-Aware Routing, ML, Neural Network, and Minimax",
            "presenter": "Presenter 1",
            "bullets": [
                "Project akhir kecerdasan buatan",
                "Web-based simulation using Streamlit",
                "Combines formal AI search and real-world map visualization",
            ],
            "notes": "Buka dengan menjelaskan bahwa proyek ini menyatukan beberapa topik AI dalam satu simulasi kurir.",
        },
        {
            "title": "Problem Background",
            "presenter": "Presenter 1",
            "bullets": [
                "Courier routing is not only about shortest distance",
                "Obstacles, weather, congestion, and decisions affect route quality",
                "Need an explainable route recommendation system",
            ],
            "notes": "Tekankan bahwa rute terpendek belum tentu rute terbaik jika ada risiko cuaca atau macet.",
        },
        {
            "title": "Project Objective",
            "presenter": "Presenter 1",
            "bullets": [
                "Simulate intelligent courier navigation",
                "Compare BFS, A*, and Weather-Aware A*",
                "Visualize route on grid and OpenStreetMap",
                "Add energy prediction and game AI module",
            ],
            "notes": "Jelaskan target proyek: bukan aplikasi logistik nyata, tetapi simulasi pembelajaran AI yang lengkap.",
        },
        {
            "title": "System Scope",
            "presenter": "Presenter 1",
            "bullets": [
                "8x8 formal grid state space",
                "Smart courier agent moves from warehouse to customer",
                "Obstacles and weather risk affect route selection",
                "Real road map is a geospatial extension",
            ],
            "notes": "Bedakan grid formal untuk algoritma AI dan peta jalan asli untuk visualisasi geospasial.",
        },
        {
            "title": "State Space Modeling",
            "presenter": "Presenter 1",
            "bullets": [
                "Initial State: warehouse coordinate, for example (0, 0)",
                "Actions: Up, Down, Left, Right",
                "Transition Model: moving changes one grid cell",
                "Goal Test: courier position equals customer coordinate",
                "Path Cost: movement cost and optional risk cost",
            ],
            "notes": "Contoh sederhana: dari (0, 0), aksi Right membuat posisi menjadi (0, 1).",
        },
        {
            "title": "BFS",
            "presenter": "Presenter 1",
            "bullets": [
                "BFS means Breadth-First Search",
                "Searches level by level",
                "Does not use direction estimation",
                "Good as baseline",
                "Can explore many nodes",
            ],
            "notes": "BFS mudah dijelaskan sebagai pencarian yang merata ke semua arah terdekat.",
        },
        {
            "title": "A* and Manhattan Distance",
            "presenter": "Presenter 2",
            "bullets": [
                "A* uses cost and heuristic",
                "Formula: f(n) = g(n) + h(n)",
                "h(n) uses Manhattan Distance",
                "More directed than BFS",
            ],
            "notes": "Jelaskan g(n) sebagai biaya yang sudah ditempuh dan h(n) sebagai perkiraan sisa jarak.",
            "formula": "f(n) = g(n) + h(n)",
        },
        {
            "title": "Weather-Aware A*",
            "presenter": "Presenter 2",
            "bullets": [
                "Adds weather and traffic penalty",
                "Route can be longer but safer",
                "Weighted Cost = Distance + Weather Penalty + Traffic Penalty",
                "Better for risk-aware routing",
            ],
            "notes": "Tekankan trade-off: rute aman bisa sedikit lebih panjang tetapi lebih rendah risiko.",
            "formula": "Weighted Cost = Distance + Weather Penalty + Traffic Penalty",
        },
        {
            "title": "Bayesian Weather Risk",
            "presenter": "Presenter 2",
            "bullets": [
                "Weather affects traffic probability",
                "P(Traffic | Weather)",
                "Cerah, Hujan Ringan, Hujan Sedang, Hujan Deras",
                "Simulated probability, not live weather data",
            ],
            "notes": "Sebutkan bahwa probabilitas digunakan untuk edukasi dan bukan data cuaca langsung.",
            "formula": "P(Traffic | Weather)",
        },
        {
            "title": "ML and Neural Network",
            "presenter": "Presenter 2",
            "bullets": [
                "Linear Regression predicts remaining courier energy",
                "MLPRegressor acts as basic Neural Network",
                "Input: route length, obstacle count, weather",
                "Output: predicted remaining energy",
                "Uses synthetic educational data",
            ],
            "notes": "Jelaskan bahwa model prediksi energi bersifat simulasi dengan data buatan.",
        },
        {
            "title": "Tic-Tac-Toe AI",
            "presenter": "Presenter 2",
            "bullets": [
                "Mini-game unlocked after courier reaches customer",
                "Human = X",
                "AI = O",
                "AI uses Minimax",
                "Alpha-Beta Pruning reduces unnecessary search",
            ],
            "notes": "Hubungkan modul ini dengan adversarial decision making dalam capstone AI.",
        },
        {
            "title": "Interactive Map Breakthrough",
            "presenter": "Presenter 3",
            "bullets": [
                "Early version used straight grid-to-map lines",
                "Problem: route cut through buildings, parks, or cemetery",
                "Fixed using OpenStreetMap road network",
                "OSMnx + NetworkX now route through real road graph",
                "Folium renders interactive map",
            ],
            "notes": "Ini bagian showcase. Tunjukkan bahwa route sekarang mengikuti jalan asli, bukan garis lurus.",
        },
        {
            "title": "Explainable Route Recommendation",
            "presenter": "Presenter 3",
            "bullets": [
                "System explains why a route is selected",
                "Shows road names",
                "Shows risk-weighted cost",
                "Shows avoided risky corridors",
                "Distinguishes shortest route and recommended route",
            ],
            "notes": "Tekankan explainability: pengguna bisa membaca alasan, bukan hanya menerima output.",
        },
        {
            "title": "Technical Challenges Fixed",
            "presenter": "Presenter 3",
            "bullets": [
                "Map disappeared after route calculation",
                "Fixed by rendering Folium HTML directly through components.html",
                "Route lines were missing",
                "Fixed coordinate geometry and PolyLine rendering",
                "Separated grid route from real road route",
            ],
            "notes": "Sampaikan sebagai proses engineering: bug ditemukan, dianalisis, lalu diperbaiki dengan solusi stabil.",
        },
        {
            "title": "Conclusion and Future Ideas",
            "presenter": "Presenter 3",
            "bullets": [
                "Project meets AI capstone requirements",
                "Combines search, probability, ML, neural network, minimax, and map visualization",
                "Future: real weather API, real traffic API, multi-courier optimization",
                "Future: delivery priority, OSRM/GraphHopper, mobile dashboard",
                "Future: historical delivery dataset and smarter energy model",
            ],
            "notes": "Tutup dengan menyebut hasil utama dan arah pengembangan yang realistis.",
        },
    ]


def presentation_dictionary_entries():
    terms = [
        ("BFS", "Breadth-First Search, algoritma yang mencari rute dengan mengecek titik terdekat secara bertahap."),
        ("A*", "Algoritma pencarian yang memakai biaya dan perkiraan jarak agar lebih terarah."),
        ("Heuristic", "Perkiraan sederhana untuk membantu algoritma memilih arah yang menjanjikan."),
        ("Manhattan Distance", "Jarak grid berdasarkan beda baris ditambah beda kolom."),
        ("Node", "Titik dalam graph, misalnya sel grid atau titik jalan."),
        ("Edge", "Hubungan antar titik, misalnya segmen jalan."),
        ("Weighted Cost", "Biaya total setelah jarak ditambah penalty risiko."),
        ("Weather Penalty", "Tambahan biaya karena risiko cuaca simulasi."),
        ("Traffic Penalty", "Tambahan biaya karena peluang macet simulasi."),
        ("Bayesian Probability", "Cara membaca peluang berdasarkan kondisi yang diketahui."),
        ("Machine Learning", "Metode komputer belajar pola dari data untuk prediksi."),
        ("Neural Network", "Model prediksi berlapis yang bisa menangkap pola non-linear."),
        ("Minimax", "Algoritma game yang memilih langkah terbaik dengan mempertimbangkan lawan."),
        ("Alpha-Beta Pruning", "Teknik memotong cabang pencarian yang tidak perlu."),
        ("OpenStreetMap", "Peta terbuka dari komunitas."),
        ("OSMnx", "Library untuk mengambil jaringan jalan dari OpenStreetMap."),
        ("NetworkX", "Library untuk menghitung graph seperti jaringan jalan."),
        ("Folium", "Library untuk membuat peta interaktif berbasis Leaflet."),
        ("Route Geometry", "Daftar koordinat yang membentuk garis rute di peta."),
        ("Session State", "Penyimpanan sementara Streamlit agar data tidak hilang saat rerun."),
    ]
    return pd.DataFrame(terms, columns=["Technical Term", "Penjelasan sederhana"])


def render_presentation_tab():
    slides = presentation_slides()
    total_slides = len(slides)
    st.subheader("Presentation")
    st.caption("Pitch-deck mode untuk UAS Smart Courier AI. Total target durasi: 7-10 menit.")

    st.markdown(
        """
<style>
.presentation-slide {
    background: linear-gradient(135deg, #111827 0%, #1f2937 58%, #0f172a 100%);
    border: 1px solid rgba(96, 165, 250, 0.35);
    border-radius: 12px;
    padding: 34px 38px;
    margin: 10px 0 18px 0;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.28);
}
.presentation-kicker {
    color: #93c5fd;
    font-size: 0.9rem;
    font-weight: 700;
    text-transform: uppercase;
}
.presentation-title {
    color: #f8fafc;
    font-size: 2.5rem;
    font-weight: 800;
    margin: 8px 0 4px 0;
}
.presentation-subtitle {
    color: #cbd5e1;
    font-size: 1.05rem;
    margin-bottom: 22px;
}
.presentation-bullets li {
    color: #e5e7eb;
    font-size: 1.12rem;
    margin: 10px 0;
}
.presentation-badge {
    display: inline-block;
    color: #fee2e2;
    background: rgba(239, 68, 68, 0.18);
    border: 1px solid rgba(239, 68, 68, 0.45);
    border-radius: 999px;
    padding: 5px 12px;
    font-weight: 700;
}
</style>
""",
        unsafe_allow_html=True,
    )

    if st.button("Start Presentation", key="start_presentation"):
        st.session_state.presentation_slide = 1

    nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
    with nav_col1:
        if st.button("Previous Slide", disabled=st.session_state.presentation_slide <= 1):
            st.session_state.presentation_slide -= 1
    with nav_col2:
        selected_slide = st.selectbox(
            "Jump to Slide",
            range(1, total_slides + 1),
            index=st.session_state.presentation_slide - 1,
            format_func=lambda value: f"Slide {value}: {slides[value - 1]['title']}",
        )
        st.session_state.presentation_slide = selected_slide
    with nav_col3:
        if st.button("Next Slide", disabled=st.session_state.presentation_slide >= total_slides):
            st.session_state.presentation_slide += 1

    current_index = st.session_state.presentation_slide - 1
    slide = slides[current_index]
    progress_value = st.session_state.presentation_slide / total_slides
    st.progress(progress_value, text=f"Slide {st.session_state.presentation_slide} of {total_slides}")

    bullet_html = "".join(f"<li>{bullet}</li>" for bullet in slide["bullets"])
    subtitle_html = f"<div class='presentation-subtitle'>{slide.get('subtitle', '')}</div>" if slide.get("subtitle") else ""
    st.markdown(
        f"""
<div class="presentation-slide">
    <div class="presentation-kicker">Slide {st.session_state.presentation_slide} of {total_slides}</div>
    <div class="presentation-title">{slide['title']}</div>
    {subtitle_html}
    <span class="presentation-badge">{slide['presenter']}</span>
    <ul class="presentation-bullets">{bullet_html}</ul>
</div>
""",
        unsafe_allow_html=True,
    )
    if slide.get("formula"):
        st.code(slide["formula"])
    with st.expander("Speaker Notes", expanded=True):
        st.write(slide["notes"])

    with st.expander("Full Presentation Overview"):
        overview_df = pd.DataFrame(
            [
                {
                    "Slide": index + 1,
                    "Title": item["title"],
                    "Presenter": item["presenter"],
                    "Cue": item["bullets"][0],
                }
                for index, item in enumerate(slides)
            ]
        )
        st.dataframe(overview_df, width="stretch")

    with st.expander("Table of Contents"):
        for index, item in enumerate(slides, start=1):
            st.write(f"{index}. {item['title']} - {item['presenter']}")

    with st.expander("Presentation Flow for 3 People", expanded=True):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Presenter": "Presenter 1 - isi nama",
                        "Slides": "1-6",
                        "Focus": "Background, objective, state space, BFS",
                        "Speaking cue": "Mulai dari masalah dan model dasar AI.",
                        "Estimated duration": "3 minutes",
                    },
                    {
                        "Presenter": "Presenter 2 - isi nama",
                        "Slides": "7-11",
                        "Focus": "A*, weather-aware routing, Bayes, ML, NN, Minimax",
                        "Speaking cue": "Jelaskan metode AI dan rumus kunci.",
                        "Estimated duration": "3-4 minutes",
                    },
                    {
                        "Presenter": "Presenter 3 - isi nama",
                        "Slides": "12-15",
                        "Focus": "Interactive map, bug fixes, explainability, conclusion",
                        "Speaking cue": "Tunjukkan breakthrough map dan penutup.",
                        "Estimated duration": "3 minutes",
                    },
                ]
            ),
            width="stretch",
        )

    with st.expander("Technical Dictionary"):
        st.dataframe(presentation_dictionary_entries(), width="stretch")


def main():
    st.set_page_config(page_title="Smart Courier AI", layout="wide")

    current_url = str(getattr(st.context, "url", "") or "")
    if current_url.rstrip("/").endswith("/presentation"):
        render_presentation_deck()
        return

    initialize_state()

    st.title("Smart Courier AI")
    st.caption(
        "Simulasi Navigasi Kurir Cerdas Berbasis BFS, A*, Bayes, ML, Neural Network, dan Minimax"
    )

    st.sidebar.header("Controls")
    st.sidebar.write(f"Grid size: {GRID_SIZE}x{GRID_SIZE}")
    start_row = st.sidebar.selectbox("Start Row", range(GRID_SIZE), index=0)
    start_col = st.sidebar.selectbox("Start Col", range(GRID_SIZE), index=0)
    goal_row = st.sidebar.selectbox("Goal Row", range(GRID_SIZE), index=7)
    goal_col = st.sidebar.selectbox("Goal Col", range(GRID_SIZE), index=7)
    weather = st.sidebar.selectbox("Weather", ["Cerah", "Hujan"])
    selected_city = st.sidebar.selectbox(
        "Simulated City Center",
        list(CITY_CENTERS.keys()),
        index=list(CITY_CENTERS.keys()).index(st.session_state.selected_city),
    )
    st.session_state.selected_city = selected_city

    start = (start_row, start_col)
    goal = (goal_row, goal_col)

    if st.session_state.last_start_goal != (start, goal):
        st.session_state.obstacles = {
            obstacle
            for obstacle in st.session_state.obstacles
            if obstacle not in {start, goal}
        }
        reset_results()
        reset_tic_tac_toe()
        st.session_state.last_start_goal = (start, goal)

    if start == goal:
        st.sidebar.warning("Start dan goal berada di posisi yang sama.")

    if st.sidebar.button("Generate Obstacles"):
        st.session_state.obstacles = generate_obstacles(GRID_SIZE, start, goal)
        reset_results()
        reset_tic_tac_toe()

    if st.sidebar.button("Run BFS"):
        st.session_state.bfs_result = bfs(start, goal, GRID_SIZE, st.session_state.obstacles)
        st.session_state.comparison = None

    if st.sidebar.button("Run A*"):
        st.session_state.astar_result = astar(start, goal, GRID_SIZE, st.session_state.obstacles)
        st.session_state.comparison = None

    if st.sidebar.button("Run Weather-Aware A*"):
        st.session_state.weather_astar_result = astar_weather_aware(
            start,
            goal,
            GRID_SIZE,
            st.session_state.obstacles,
            st.session_state.weather_costs,
        )
        st.session_state.comparison = None

    if st.sidebar.button("Compare BFS, A* & Weather-Aware A*"):
        bfs_result = bfs(start, goal, GRID_SIZE, st.session_state.obstacles)
        astar_result = astar(start, goal, GRID_SIZE, st.session_state.obstacles)
        weather_astar_result = astar_weather_aware(
            start,
            goal,
            GRID_SIZE,
            st.session_state.obstacles,
            st.session_state.weather_costs,
        )
        st.session_state.bfs_result = bfs_result
        st.session_state.astar_result = astar_result
        st.session_state.weather_astar_result = weather_astar_result
        st.session_state.comparison = build_comparison_dataframe(
            bfs_result, astar_result, weather_astar_result
        )

    if st.sidebar.button("Reset Grid"):
        st.session_state.obstacles = set()
        reset_results()
        reset_tic_tac_toe()

    displayed_route_name, displayed_route = get_displayed_route()
    path_to_render = displayed_route["path"] if displayed_route else None
    route_found = displayed_route is not None

    tab_nav, tab_map, tab_eval, tab_energy, tab_ttt, tab_docs = st.tabs(
        [
            "Navigation Simulation",
            "Interactive City Map",
            "Algorithm Evaluation",
            "Weather and Energy Prediction",
            "Tic-Tac-Toe AI",
            "Documentation and Ethics",
        ]
    )

    with tab_nav:
        st.subheader("Courier Grid")
        if displayed_route:
            st.markdown(
                f"**Current displayed route:** {displayed_route_name} | "
                f"**Path length:** {displayed_route['path_length']} | "
                f"**Total cost:** {displayed_route['total_cost']} | "
                f"**Nodes explored:** {displayed_route['nodes_explored']}"
            )
        else:
            st.markdown(
                "**Current displayed route:** None | **Path length:** 0 | "
                "**Total cost:** 0 | **Nodes explored:** 0"
            )
            if st.session_state.bfs_result or st.session_state.astar_result:
                st.warning("No route exists for the latest completed search.")

        st.markdown(
            render_grid_html(
                GRID_SIZE,
                start,
                goal,
                st.session_state.obstacles,
                path=path_to_render,
                courier_pos=start,
            ),
            unsafe_allow_html=True,
        )

        with st.expander("Raw Grid Data"):
            grid_data = render_grid_data(
                GRID_SIZE,
                start,
                goal,
                st.session_state.obstacles,
                path=path_to_render,
            )
            st.dataframe(pd.DataFrame(grid_data), width="stretch")
            st.caption("S = Start, G = Goal, X = Obstacle, * = Path, . = Empty road")

    with tab_map:
        st.subheader("Interactive City Map")
        st.info(
            "This OpenStreetMap layer is only a geospatial visualization. "
            "The formal AI state space remains the 8x8 grid."
        )

        center_lat, center_lon = CITY_CENTERS[selected_city]
        map_col1, map_col2, map_col3 = st.columns(3)
        with map_col1:
            st.metric("City", selected_city)
        with map_col2:
            weather_seed = st.number_input("Weather Seed", min_value=0, value=42, step=1)
        with map_col3:
            weather_zone_count = st.number_input(
                "Number of Weather Zones",
                min_value=0,
                max_value=GRID_SIZE * GRID_SIZE,
                value=8,
                step=1,
            )

        if st.button("Generate Weather", key="generate_weather"):
            st.session_state.weather_zones = generate_weather_zones(
                GRID_SIZE,
                center_lat,
                center_lon,
                seed=int(weather_seed),
                zone_count=int(weather_zone_count),
            )
            st.session_state.weather_costs = weather_cost_matrix(
                st.session_state.weather_zones
            )
            st.session_state.weather_astar_result = None
            st.session_state.comparison = None
            reset_road_routes("Configuration changed. Recalculate road routes.")

        road_radius = st.slider(
            "Road Network Radius (meters)",
            min_value=1000,
            max_value=5000,
            value=2500,
            step=500,
        )
        st.caption(
            "The 8x8 grid is the formal AI state-space model. The road graph "
            "is a separate OpenStreetMap routing extension using real road nodes "
            "and edges."
        )
        st.info(
            "Grid BFS and A* are evaluated in the formal 8x8 state space. "
            "The routes shown on this map are separate road-network routes "
            "calculated on OpenStreetMap edges."
        )

        current_fingerprint = create_route_fingerprint(
            selected_city,
            start,
            goal,
            road_radius,
            weather_seed,
            weather_zone_count,
        )
        stored_route_is_current = road_route_state_is_current(
            st.session_state,
            current_fingerprint,
        )
        if st.session_state.road_route_fingerprint and not stored_route_is_current:
            reset_road_routes("Configuration changed. Recalculate road routes.")

        calculate_routes_clicked = st.button(
            "Load / Calculate Real Road Routes",
            key="load_road_routes",
        )

        if calculate_routes_clicked:
            st.session_state.road_route_error = None
            try:
                with st.spinner("Loading OpenStreetMap road network..."):
                    road_graph = load_street_graph(
                        center_lat,
                        center_lon,
                        distance_m=int(road_radius),
                        network_type="drive",
                    )

                start_lat = center_lat + start[0] * -0.003
                start_lon = center_lon + start[1] * 0.003
                goal_lat = center_lat + goal[0] * -0.003
                goal_lon = center_lon + goal[1] * 0.003
                origin_node, snapped_start = snap_to_nearest_node(road_graph, start_lat, start_lon)
                destination_node, snapped_goal = snap_to_nearest_node(road_graph, goal_lat, goal_lon)

                shortest_route = calculate_shortest_road_route(
                    road_graph, origin_node, destination_node
                )
                weighted_graph = apply_weather_risk_to_graph(
                    road_graph, st.session_state.weather_zones
                )
                weather_route = calculate_weather_aware_road_route(
                    weighted_graph, origin_node, destination_node
                )
                shortest_segments = (
                    get_route_segment_details(weighted_graph, shortest_route["route_nodes"], weight="length")
                    if shortest_route["found"]
                    else []
                )
                weather_segments = (
                    get_route_segment_details(weighted_graph, weather_route["route_nodes"], weight="weighted_cost")
                    if weather_route["found"]
                    else []
                )
                shortest_gdf = (
                    route_to_gdf_safe(
                        road_graph,
                        shortest_route["route_nodes"],
                        weight="length",
                    )
                    if shortest_route["found"]
                    else None
                )
                shortest_geometry_result = (
                    route_gdf_to_latlon(
                        road_graph,
                        shortest_route["route_nodes"],
                        shortest_gdf,
                    )
                    if shortest_route["found"]
                    else {"coordinates": [], "fallback_edges": []}
                )
                weather_gdf = (
                    route_to_gdf_safe(
                        weighted_graph,
                        weather_route["route_nodes"],
                        weight="weighted_cost",
                    )
                    if weather_route["found"]
                    else None
                )
                geometry_result = (
                    route_gdf_to_latlon(
                        weighted_graph,
                        weather_route["route_nodes"],
                        weather_gdf,
                    )
                    if weather_route["found"]
                    else {"coordinates": [], "fallback_edges": []}
                )
                shortest_coordinates = shortest_geometry_result["coordinates"]
                weather_coordinates = geometry_result["coordinates"]
                shortest_folium_valid, shortest_folium_message = validate_folium_route_coordinates(
                    shortest_coordinates,
                    (center_lat, center_lon),
                )
                weather_folium_valid, weather_folium_message = validate_folium_route_coordinates(
                    weather_coordinates,
                    (center_lat, center_lon),
                )
                validation = (
                    validate_route_geometry(
                        weighted_graph,
                        weather_route["route_nodes"],
                        geometry_result["coordinates"],
                        summed_edge_length=weather_route["distance_m"],
                    )
                    if weather_route["found"]
                    else {"valid": False, "warnings": ["No weather-aware road route found."]}
                )

                if shortest_route["found"] and not shortest_folium_valid:
                    raise ValueError(f"Shortest route geometry is invalid: {shortest_folium_message}")
                if weather_route["found"] and not weather_folium_valid:
                    raise ValueError(f"Weather-aware route geometry is invalid: {weather_folium_message}")
                if weather_route["found"] and not validation["valid"]:
                    raise ValueError(
                        "Road route geometry looked suspicious, so it was not displayed. "
                        "Open Road Routing Diagnostics for details."
                    )

                explanation = build_route_explanation(
                    shortest_route,
                    weather_route,
                    shortest_segments,
                    weather_segments,
                )
                comparison_df = pd.DataFrame(
                    [
                        route_summary_row(
                            "Shortest Road Route",
                            shortest_route,
                            shortest_segments,
                            "Baseline shortest road distance",
                        ),
                        route_summary_row(
                            "Weather-Aware Road Route",
                            weather_route,
                            weather_segments,
                            "Recommended when weighted cost is lower",
                        ),
                    ]
                )
                diagnostics = {
                    "graph_node_count": road_graph.number_of_nodes(),
                    "graph_edge_count": road_graph.number_of_edges(),
                    "origin_node": origin_node,
                    "destination_node": destination_node,
                    "original_start_coordinate": (start_lat, start_lon),
                    "snapped_start_coordinate": snapped_start,
                    "original_goal_coordinate": (goal_lat, goal_lon),
                    "snapped_goal_coordinate": snapped_goal,
                    "start_snap_distance_m": haversine_m(
                        start_lat, start_lon, snapped_start[0], snapped_start[1]
                    ),
                    "goal_snap_distance_m": haversine_m(
                        goal_lat, goal_lon, snapped_goal[0], snapped_goal[1]
                    ),
                    "route_node_count": len(weather_route.get("route_nodes", [])),
                    "route_edge_count": max(len(weather_route.get("route_nodes", [])) - 1, 0),
                    "summed_edge_length": weather_route.get("distance_m", 0),
                    "generated_geometry_coordinate_count": len(geometry_result["coordinates"]),
                    "fallback_geometry_edges": geometry_result["fallback_edges"],
                    "shortest_nodes": len(shortest_route.get("route_nodes", [])),
                    "weather_nodes": len(weather_route.get("route_nodes", [])),
                    "shortest_coordinates": shortest_coordinates,
                    "weather_coordinates": weather_coordinates,
                    "shortest_coordinate_count": len(shortest_coordinates),
                    "weather_coordinate_count": len(weather_coordinates),
                    "shortest_first": shortest_coordinates[0] if shortest_coordinates else None,
                    "shortest_last": shortest_coordinates[-1] if shortest_coordinates else None,
                    "weather_first": weather_coordinates[0] if weather_coordinates else None,
                    "weather_last": weather_coordinates[-1] if weather_coordinates else None,
                    "shortest_bounds": coordinate_bounds(shortest_coordinates),
                    "weather_bounds": coordinate_bounds(weather_coordinates),
                    "shortest_folium_validation": shortest_folium_message,
                    "weather_folium_validation": weather_folium_message,
                    "route_validation_status": validation,
                    "active_route_fingerprint": current_fingerprint,
                }
                graph_meta = {
                    "node_count": road_graph.number_of_nodes(),
                    "edge_count": road_graph.number_of_edges(),
                    "network_type": "drive",
                    "simplified": True,
                }
                segment_details = {
                    "shortest": shortest_segments,
                    "weather": weather_segments,
                    "merged_weather": merge_consecutive_same_roads(weather_segments),
                }
                persist_road_route_state(
                    st.session_state,
                    current_fingerprint,
                    shortest_route,
                    weather_route,
                    explanation,
                    comparison_df,
                    segment_details,
                    st.session_state.weather_zones,
                    graph_meta,
                    [{"coordinates": shortest_coordinates}],
                    [{"coordinates": weather_coordinates}],
                    diagnostics,
                )
                st.session_state.road_graph = road_graph
                st.session_state.weighted_road_graph = weighted_graph
                st.session_state.shortest_road_route = shortest_route
                st.session_state.weather_road_route = weather_route
                st.session_state.shortest_road_segments = shortest_segments
                st.session_state.weather_road_segments = weather_segments
                st.session_state.road_summary_rows = segment_details["merged_weather"]
                st.session_state.road_route_valid = bool(validation["valid"])
            except Exception as exc:
                reset_road_routes(str(exc))

        if st.session_state.road_route_error:
            st.warning(st.session_state.road_route_error)

        route_ready = road_route_state_is_current(st.session_state, current_fingerprint)
        folium_map = None
        if route_ready:
            shortest_coordinates = (
                st.session_state.road_shortest_route.get("coordinates", [])
                if st.session_state.road_shortest_route
                else []
            )
            weather_coordinates = (
                st.session_state.road_weather_route.get("coordinates", [])
                if st.session_state.road_weather_route
                else []
            )
            shortest_valid, shortest_message = validate_folium_route_coordinates(
                shortest_coordinates,
                (center_lat, center_lon),
            )
            weather_valid, weather_message = validate_folium_route_coordinates(
                weather_coordinates,
                (center_lat, center_lon),
            )
            with st.expander("Route Geometry Diagnostics", expanded=False):
                st.write(
                    {
                        "shortest_nodes": len(
                            st.session_state.road_shortest_route.get("nodes", [])
                            if st.session_state.road_shortest_route
                            else []
                        ),
                        "weather_nodes": len(
                            st.session_state.road_weather_route.get("nodes", [])
                            if st.session_state.road_weather_route
                            else []
                        ),
                        "shortest_coordinates": len(shortest_coordinates),
                        "weather_coordinates": len(weather_coordinates),
                        "shortest_first": shortest_coordinates[0] if shortest_coordinates else None,
                        "shortest_last": shortest_coordinates[-1] if shortest_coordinates else None,
                        "weather_first": weather_coordinates[0] if weather_coordinates else None,
                        "weather_last": weather_coordinates[-1] if weather_coordinates else None,
                        "shortest_bounds": coordinate_bounds(shortest_coordinates),
                        "weather_bounds": coordinate_bounds(weather_coordinates),
                        "shortest_validation": shortest_message,
                        "weather_validation": weather_message,
                    }
                )
            if shortest_valid and weather_valid:
                try:
                    folium_map = build_routed_map(
                        (center_lat, center_lon),
                        start,
                        goal,
                        weather_zones=(
                            st.session_state.get("road_weather_zones")
                            or st.session_state.weather_zones
                        ),
                        shortest_route_geometry=shortest_coordinates,
                        weather_route_geometry=weather_coordinates,
                        shortest_segments=st.session_state.road_segment_details.get(
                            "shortest",
                            [],
                        ),
                        weather_segments=st.session_state.road_segment_details.get(
                            "weather",
                            [],
                        ),
                    )
                except Exception as exc:
                    st.error(f"Routed map construction failed: {exc}")
                    route_ready = False
            else:
                st.error(
                    "Route geometry is invalid. Rendering base map instead. "
                    f"Shortest: {shortest_message}; Weather-aware: {weather_message}"
                )
                route_ready = False

        if not route_ready:
            folium_map = build_base_map(
                (center_lat, center_lon),
                start,
                goal,
                weather_zones=st.session_state.weather_zones,
            )

        if folium_map is None:
            st.error("Map builder returned None.")
            folium_map = build_base_map(
                (center_lat, center_lon),
                start,
                goal,
                weather_zones=st.session_state.weather_zones,
            )

        road_route_version = (
            f"{current_fingerprint['city']}_"
            f"{current_fingerprint['start']}_"
            f"{current_fingerprint['goal']}_"
            f"{current_fingerprint['radius']}_"
            f"{current_fingerprint['weather_seed']}_"
            f"{current_fingerprint['weather_zone_count']}_"
            f"{int(route_ready)}"
        )
        st.session_state.road_route_version = road_route_version
        if route_ready:
            debug_path = Path("debug_final_routed_map.html")
            folium_map.save(str(debug_path))

        map_html = folium_map.get_root().render()
        map_html += (
            f"\n<!-- road-route-version: "
            f"{st.session_state.get('road_route_version', 0)} -->"
        )
        components.html(
            map_html,
            height=650,
            scrolling=False,
        )

        if not route_ready:
            st.info("Calculate real road routes first.")

        st.subheader("Why This Route Was Selected")
        if route_ready and st.session_state.road_route_explanation:
            explanation = st.session_state.road_route_explanation
            comparison = explanation["comparison"]
            st.write(explanation["main_reason"])
            if explanation.get("primary_roads"):
                st.write("Primary roads used:")
                for road_name in explanation["primary_roads"]:
                    st.write(f"- {road_name}")
            else:
                st.write("Road names are unavailable for several OSM segments.")
            if explanation.get("risky_roads"):
                st.write("Roads or corridors with higher simulated risk:")
                for road_name in explanation["risky_roads"][:5]:
                    st.write(f"- {road_name}")
            for reason in explanation["reasons"]:
                st.write(f"- {reason}")
            st.info(explanation["tradeoff"])

            comp_col1, comp_col2, comp_col3 = st.columns(3)
            comp_col1.metric(
                "Distance Difference",
                f"{comparison['distance_difference_m']:.0f} m",
            )
            comp_col2.metric(
                "Weighted-Cost Difference",
                f"{comparison['weighted_cost_difference']:.1f}",
            )
            comp_col3.metric(
                "High-Risk Segments Avoided",
                comparison["high_risk_segments_avoided"],
            )

            st.dataframe(st.session_state.road_route_comparison_df, width="stretch")
        else:
            st.info("Click Load / Calculate Real Road Routes to generate route reasoning.")

        st.subheader("Roads Used by the Recommended Route")
        if route_ready and st.session_state.road_segment_details.get("merged_weather"):
            st.dataframe(
                pd.DataFrame(format_road_rows(st.session_state.road_segment_details["merged_weather"])),
                width="stretch",
            )
        else:
            st.info("Road-by-road explanation will appear after route calculation.")

        with st.expander("Weather Risk Grid"):
            risk_grid = render_weather_cost_grid(
                GRID_SIZE, st.session_state.weather_costs
            )
            st.dataframe(pd.DataFrame(risk_grid), width="stretch")

        with st.expander("Road Routing Diagnostics"):
            if st.session_state.road_route_diagnostics:
                st.json(st.session_state.road_route_diagnostics)
            else:
                st.info("No road routing diagnostics yet.")

        st.subheader("P(Traffic | Weather)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Weather": weather_name,
                        "P(Traffic | Weather)": profile["traffic_probability"],
                        "Rain Probability": profile["rain_probability"],
                        "Risk Cost": profile["risk_cost"],
                    }
                    for weather_name, profile in WEATHER_PROFILES.items()
                ]
            ),
            width="stretch",
        )
        st.caption(
            "Weather is randomly generated simulation data. Probabilities are "
            "predefined educational values, not live weather data."
        )

    with tab_eval:
        st.subheader("A* Heuristic Explanation")
        heuristic_value = manhattan_distance(start, goal)
        st.code("h(n) = |x_current - x_goal| + |y_current - y_goal|")
        st.write(f"Start = {start}")
        st.write(f"Goal = {goal}")
        st.write(
            f"h(start) = |{start_row} - {goal_row}| + "
            f"|{start_col} - {goal_col}| = {heuristic_value}"
        )

        col1, col2 = st.columns(2)
        with col1:
            display_search_result("BFS Result", st.session_state.bfs_result)
        with col2:
            display_search_result("A* Result", st.session_state.astar_result)

        st.subheader("Algorithm Performance Comparison")
        if st.session_state.comparison is not None:
            st.dataframe(st.session_state.comparison, width="stretch")
            if st.session_state.weather_astar_result is not None:
                st.write(
                    get_three_way_comparison_analysis(
                        st.session_state.bfs_result,
                        st.session_state.astar_result,
                        st.session_state.weather_astar_result,
                    )
                )
            else:
                st.write(get_comparison_analysis(st.session_state.bfs_result, st.session_state.astar_result))
        else:
            st.info("Klik Compare BFS vs A* untuk melihat tabel perbandingan tiga algoritma.")

    with tab_energy:
        st.subheader("Weather Risk and Energy Prediction")
        st.caption(
            "Flow: pilih cuaca, isi parameter rute, lalu klik tombol prediksi. "
            "Bisa manual tanpa harus menjalankan A* dulu."
        )

        input_col1, input_col2 = st.columns(2)
        with input_col1:
            energy_input_mode = st.radio(
                "Mode input prediksi energi",
                ["Manual", "Gunakan hasil A* jika tersedia"],
                horizontal=True,
            )
            selected_weather = st.selectbox(
                "Cuaca untuk analisis dan prediksi",
                ["Cerah", "Hujan"],
                index=0 if weather == "Cerah" else 1,
                key="energy_weather_input",
            )
        with input_col2:
            default_route_length = (
                int(st.session_state.astar_result["path_length"])
                if st.session_state.astar_result and st.session_state.astar_result["found"]
                else 6
            )
            default_obstacle_count = len(st.session_state.obstacles) or 1
            manual_route_length = st.number_input(
                "Panjang rute / route length (langkah)",
                min_value=0,
                max_value=100,
                value=default_route_length,
                step=1,
            )
            manual_obstacle_count = st.number_input(
                "Jumlah rintangan di sekitar rute",
                min_value=0,
                max_value=64,
                value=default_obstacle_count,
                step=1,
            )

        if (
            energy_input_mode == "Gunakan hasil A* jika tersedia"
            and st.session_state.astar_result
            and st.session_state.astar_result["found"]
        ):
            route_length = st.session_state.astar_result["path_length"]
            obstacle_count = len(st.session_state.obstacles)
            input_source = "Otomatis dari hasil A*"
        else:
            route_length = int(manual_route_length)
            obstacle_count = int(manual_obstacle_count)
            input_source = "Manual"

        st.subheader("Weather Risk Analysis")
        weather_risk = calculate_weather_risk(selected_weather)
        weather_col1, weather_col2, weather_col3 = st.columns(3)
        weather_col1.metric("Cuaca", weather_risk["weather"])
        weather_col2.metric(
            f"P(Macet | {weather_risk['weather']})",
            f"{weather_risk['jam_probability']:.2f}",
        )
        weather_col3.metric("Risk Level", weather_risk["risk_level"])
        st.write(f"Rekomendasi: {weather_risk['recommendation']}")
        st.info(
            "Analisis ini memakai probabilitas simulasi, bukan data cuaca atau traffic real-time."
        )

        st.subheader("Energy Prediction")
        st.write(
            f"Input aktif: **{input_source}** | Route length = **{route_length}** | "
            f"Rintangan = **{obstacle_count}** | Cuaca = **{selected_weather}**"
        )

        predict_clicked = st.button("Prediksi Energi", type="primary")
        if not predict_clicked:
            st.info("Isi input di atas lalu klik Prediksi Energi.")
        else:
            linear_energy = predict_energy_remaining(route_length, obstacle_count, selected_weather)
            neural_energy = predict_neural_energy_remaining(route_length, obstacle_count, selected_weather)
            avg_energy = (linear_energy + neural_energy) / 2
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Linear Regression", f"{linear_energy:.2f}%")
            metric_col2.metric("Neural Network", f"{neural_energy:.2f}%")
            metric_col3.metric("Rata-rata Prediksi", f"{avg_energy:.2f}%")

            if avg_energy >= 70:
                st.success(f"Energi cukup ({avg_energy:.1f}%) - rute aman ditempuh.")
            elif avg_energy >= 40:
                st.warning(f"Energi sedang ({avg_energy:.1f}%) - rute masih mungkin, tetapi perlu perhatian.")
            else:
                st.error(f"Energi rendah ({avg_energy:.1f}%) - sebaiknya cari rute lain atau isi ulang energi.")

            st.caption(
                "Model memakai data sintetis. Semakin panjang rute, semakin banyak rintangan, "
                "dan cuaca hujan biasanya membuat prediksi sisa energi lebih rendah."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": "Linear Regression",
                            "Predicted Energy": f"{linear_energy:.2f}%",
                            "Keterangan": "Model machine learning linear sederhana",
                        },
                        {
                            "Model": "MLPRegressor",
                            "Predicted Energy": f"{neural_energy:.2f}%",
                            "Keterangan": "Model neural network sederhana",
                        },
                    ]
                ),
                width="stretch",
            )

    with tab_ttt:
        display_tic_tac_toe_section(is_unlocked=route_found)

    with tab_docs:
        render_documentation_tab(start, goal, weather, selected_city, route_found)


if __name__ == "__main__":
    main()
