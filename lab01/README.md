# Lab 01 — Path Planning with A\* and D\* Lite

[astar_dstar_dashboard.py](astar_dstar_dashboard.py)

This lab compares A* shortest-path search with D* Lite incremental replanning on an obstacle grid.

## Run

Start in the `lab01` folder with Python 3.12.

```bash
python -m pip install numpy matplotlib
python astar_dstar_dashboard.py
```

Use the same grid for A* and D* Lite. Insert an obstacle on a planned path to compare replanning. Pass `--seed 5` to try a different grid.
