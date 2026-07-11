# State Space Definition

## Initial State

The courier starts at the warehouse coordinate, for example (0, 0).

## Actions

The available actions are:

- Up
- Down
- Left
- Right

## Transition Model

The agent moves one cell according to the selected action if:

- The destination remains inside the grid.
- The destination is not a traffic obstacle.

## Goal Test

The goal test is true when:

```text
current_position == goal_position
```

## Path Cost

Base path cost is 1 cost unit per movement.

Weather risk is displayed as a separate Bayesian simulation value and is not mixed into the BFS or A* base path cost.

## Interactive Map Layer

The OpenStreetMap view is a visualization layer only. The actual AI search state remains a grid coordinate `(row, col)` in the 8x8 state space.

Grid coordinates are converted into simulated latitude/longitude positions for presentation. The map does not calculate a real road route and does not use live traffic, live weather, geocoding, OSRM, GraphHopper, Google Maps, or paid APIs.

## Road-Network Extension

The road-network extension uses OpenStreetMap data through OSMnx and NetworkX. It is not the formal BFS/A* state space.

- Grid states are `(row, col)` cells.
- Road graph nodes are real road intersections or OSM graph nodes.
- Road graph edges are real road segments.
- Shortest road routing uses edge length.
- Weather-aware road routing uses edge length plus simulated weather and traffic penalties.

This extension improves presentation realism while keeping the capstone's formal search model anchored to the 8x8 grid.
