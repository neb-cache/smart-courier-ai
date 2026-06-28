# Smart Courier AI

Smart Courier AI is a simple Streamlit-based simulation for an intelligent courier agent moving on an 8x8 grid from a warehouse/start position to a customer/goal position.

This initial MVP compares BFS and A* Search, shows pathfinding performance, includes a simple Bayesian weather-risk module, includes a simple ML energy prediction module, and prepares a placeholder section for a Tic-Tac-Toe mini-game using Minimax with Alpha-Beta Pruning.

## Features

- 8x8 courier grid simulation
- Start and goal position controls
- Random obstacle generation
- BFS pathfinding
- A* Search with Manhattan Distance heuristic
- BFS vs A* performance comparison table
- Bayesian weather congestion-risk output
- Machine Learning energy prediction
- Minimax Alpha-Beta placeholder section

## Tech Stack

- Python
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## How to Run Locally

1. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:

   ```bash
   venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the app:

   ```bash
   streamlit run app.py
   ```

## Deployment Note

This project can be deployed to Streamlit Community Cloud by connecting the GitHub repository and setting `app.py` as the main app file.

## Capstone Alignment

- State Space Modeling
- BFS and A* Search
- Manhattan Distance heuristic
- Performance comparison table
- Bayesian weather uncertainty
- Machine Learning energy prediction
- Minimax Alpha-Beta placeholder
