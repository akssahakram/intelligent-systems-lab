# Lab 03 — Robot Localization using HMM and Filtering

[hmm_robot_localization.py](hmm_robot_localization.py)

This lab uses Hidden Markov Model belief updates to localize a robot with noisy observations.

## Run

Start in the `lab03` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy matplotlib
python hmm_robot_localization.py
```

Set the sensor bit-flip probability, step through the noisy observations, then run the Monte Carlo comparison to measure localization error.
