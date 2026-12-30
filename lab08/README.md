# Lab 08 — MLP Classification for Quadcopter Flight-Mode Recognition

[mlp_playground.py](mlp_playground.py)

This lab evaluates how nonlinear MLP classifiers compare to linear baselines for quadcopter flight modes.

## Run

Start in the `lab08` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy matplotlib scikit-learn pandas
python mlp_playground.py
```

Generate the flights in the dashboard, then compare models with different hidden-layer depths. The program also accepts a compatible CSV file.
