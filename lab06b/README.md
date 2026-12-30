# Lab 06b — Switching Kalman Filter for Quadcopter State Estimation

[quadcopter_switching_kalman.py](quadcopter_switching_kalman.py)

This lab estimates a quadcopter's continuous state and changing flight modes using ordinary and switching Kalman filters.

## Run

Start in the `lab06b` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy matplotlib pillow
python quadcopter_switching_kalman.py
```

For a short run without the desktop interface, use `python quadcopter_switching_kalman.py --batch --method GPB2 --trials 2 --out results`. Other methods include `IMM`, `GPB1` and `PF`.
