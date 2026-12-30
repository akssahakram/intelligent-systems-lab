# Lab 07 — Linear Classification for Quadcopter Flight-Mode Recognition

[quadcopter_linear_lab.py](quadcopter_linear_lab.py)

This lab compares linear classification of straight flight and gentle turns with flight-level data splits.

## Run

Start in the `lab07` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy pandas matplotlib scikit-learn pillow
python quadcopter_linear_lab.py
```

Run `python quadcopter_linear_lab.py --no-gui --out results` to generate the CSV files and figures directly. Add `--repeats 1` for a shorter run.
