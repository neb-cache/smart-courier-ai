# State Space Definition

## Initial State

The courier starts at the warehouse coordinate, for example (0,0).

## Actions

The available actions are Up, Down, Left, and Right.

## Transition Model

The agent moves one cell according to the selected action if the destination cell is inside the grid and is not an obstacle.

## Goal Test

The goal test is true when the courier position equals the customer/goal coordinate.

## Path Cost

Each movement costs 1. Additional risk cost can be considered when rainy weather increases congestion risk.
