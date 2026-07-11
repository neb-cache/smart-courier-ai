# Smart Courier AI

## Project Overview

Smart Courier AI is a Streamlit web application for an AI capstone project. It simulates an intelligent courier agent moving on an 8x8 grid from a warehouse/start coordinate to a customer/goal coordinate while avoiding traffic obstacles.

The project demonstrates search algorithms, uncertainty modeling, machine learning, neural network prediction, adversarial decision making, and deployment-ready documentation in one focused educational simulation.

## Main Features

- 8x8 map-like courier navigation grid
- Interactive OpenStreetMap visualization layer
- Real OpenStreetMap road-network routing with OSMnx
- Random traffic obstacle generation
- Grid-to-geographic coordinate conversion
- Random simulated weather zones
- Weather risk matrix
- BFS route search
- A* Search using Manhattan Distance
- Weather-Aware A* Search
- Shortest road route and weather-aware road route
- Segment-level road route reasoning
- Algorithm performance comparison
- Bayesian weather-risk analysis
- Linear Regression energy prediction
- MLPRegressor neural network energy prediction
- Tic-Tac-Toe mini-game using Minimax
- Real Alpha-Beta Pruning log
- State Space and ethical impact documentation

## System Architecture

```text
app.py
algorithms/
  bfs.py
  astar.py
  minimax.py
modules/
  grid_utils.py
  map_visualization.py
  road_network.py
  weather_zones.py
  bayes_weather.py
  energy_ml.py
docs/
  state_space.md
tests/
```

The Streamlit app is the entry point. Algorithm files contain BFS, A*, Weather-Aware A*, and Minimax logic. Module files contain grid rendering, OpenStreetMap visualization, OSMnx road-network routing, simulated weather zones, Bayesian weather risk, and energy prediction models.

## State Space Definition

- Initial State: courier starts at the warehouse coordinate.
- Actions: Up, Down, Left, and Right.
- Transition Model: the courier moves one cell if the target cell is inside the grid and not an obstacle.
- Goal Test: `current_position == goal_position`.
- Path Cost: each valid movement costs 1. Weather risk is shown separately and is not mixed into the base path cost.

The formal state space remains the 8x8 grid. The interactive map converts grid cells into simulated latitude/longitude coordinates for presentation only.

The road-network extension is separate from the formal grid state space. Grid nodes represent abstract AI states. Road-network nodes represent real OpenStreetMap intersections and road segments.

## BFS

BFS uses `collections.deque` to explore positions level by level. It returns the path, path length, total cost, explored node count, execution time, and found status.

## A* Search

A* uses `heapq`, `g(n)`, `h(n)`, and `f(n)` to prioritize promising grid cells.

## Weather-Aware A* Search

Weather-Aware A* is an optional second A* variant. It preserves the same grid state space but adds simulated weather risk cost:

```text
step_cost = 1 + weather_risk_cost
f(n) = g(n) + h(n)
```

It may choose a longer route if that route has lower total weather risk.

## Manhattan Distance

```text
h(n) = |x_current - x_goal| + |y_current - y_goal|
```

This heuristic estimates grid distance when movement is limited to Up, Down, Left, and Right.

## Algorithm Performance Comparison

The app compares BFS, Standard A*, and Weather-Aware A* using the same grid, start, goal, obstacles, and simulated weather risk matrix. It displays Found, Nodes Explored, Path Length, Movement Cost, Weather Risk Cost, Total Cost, and Execution Time.

## Interactive OpenStreetMap Visualization

The map tab uses `folium`, `streamlit-folium`, OSMnx, NetworkX, and OpenStreetMap tiles. It supports simulated city centers for Jakarta, Bandung, and Surabaya without using geocoding APIs.

Grid coordinates are converted using:

```text
latitude = center_lat + row * lat_step
longitude = center_lon + col * lon_step
```

The map visualizes the exact BFS, A*, and Weather-Aware A* paths produced by the grid algorithms as an academic overlay. It also provides a separate road-network routing layer that snaps start and goal points to nearby drivable OSM nodes.

## Real Road-Network Routing

The road-network extension downloads a drivable OpenStreetMap graph around the selected city center using OSMnx. It calculates:

- Shortest Road Route using edge length
- Weather-Aware Road Route using distance plus simulated weather and traffic penalties

Routes follow actual OSM road geometry where available. Segment popups show road name, road type, segment length, simulated weather condition, rain probability, traffic probability, weather penalty, traffic penalty, weighted cost, and route-selection reason.

## Route Explanation Engine

The app compares shortest road routing and weather-aware road routing. It reports distance difference, rain exposure difference, traffic-risk difference, weighted-cost difference, severe weather zones avoided, and high-risk road segments avoided.

## Random Weather Simulation

Weather zones are generated from a reproducible random seed and displayed as map circles. Weather states include Cerah, Hujan Ringan, Hujan Sedang, and Hujan Deras. Each state has predefined rain probability, traffic probability, and risk cost.

The weather risk matrix remains an 8x8 grid and feeds Weather-Aware A*.

## Bayesian Weather Risk

The weather module uses predefined conditional probabilities:

- `P(Macet | Hujan) = 0.75`
- `P(Macet | Cerah) = 0.25`

This is a simulation and does not use real-time weather or traffic data.

## Machine Learning Energy Prediction

The Linear Regression model uses synthetic data with these features:

- Route length
- Obstacle count
- Weather encoded as Cerah = 0 and Hujan = 1

The output is predicted remaining energy percentage, clamped between 0 and 100.

## Neural Network Energy Prediction

The neural network uses `sklearn.neural_network.MLPRegressor` with a small architecture:

```text
hidden_layer_sizes=(8, 4)
```

It uses the same synthetic features as the Linear Regression model. It is an educational simulation, not a production model.

## Tic-Tac-Toe

The package verification mini-game unlocks after BFS or A* finds a valid courier route.

- Human = X
- AI = O
- Board = 3x3
- Human moves first
- AI responds immediately after a valid human move

## Minimax

The AI uses Minimax to evaluate possible Tic-Tac-Toe moves. AI wins receive positive scores, human wins receive negative scores, and draws receive 0.

## Alpha-Beta Pruning

Alpha-Beta Pruning cuts branches when:

```text
beta <= alpha
```

The app records pruning events from actual AI decisions and displays them in a table.

## Ethical Impact

- Customer location privacy must be protected.
- Incorrect route recommendations can cause delays or unsafe decisions.
- Synthetic training data can create bias and limitations.
- Energy predictions may not reflect real-world energy consumption.
- Human oversight remains necessary.
- The app is an educational simulation.
- The app must not be treated as a real emergency or logistics navigation system.

## Tech Stack

- Python
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pytest
- Folium
- Streamlit-Folium
- OSMnx
- NetworkX

## Project Structure

```text
smart-courier-ai/
  app.py
  requirements.txt
  README.md
  .gitignore
  algorithms/
  modules/
  docs/
  tests/
```

## Installation

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## Running Tests

```bash
pytest
```

## Deployment

The app is ready for Streamlit Community Cloud. Use `app.py` as the main entry point. No database, secrets, or external APIs are required.

## Team Members

- Member 1: Name / NIM
- Member 2: Name / NIM
- Member 3: Name / NIM

## GitHub Repository

Repository URL: TBD

## Live Application

Streamlit URL: TBD

## Limitations

- The dataset is synthetic.
- Weather is simulated using predefined probabilities.
- Traffic obstacles are simulated.
- Geographic coordinates are simulated from grid positions.
- Grid overlay routes do not follow actual road geometry.
- Road-network routes depend on OpenStreetMap data quality.
- Weather zones are not live weather data.
- Traffic probability is simulated.
- This is not a real logistics navigation system.
- There is no real-time traffic API.
- There is no live weather API.
- Real map data is limited to OpenStreetMap road geometry and may be incomplete.
