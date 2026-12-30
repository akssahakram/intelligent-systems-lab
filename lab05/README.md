# Lab 05 — System for Tracking Multiple Agents (HMM)

[trackingmultipleagents.py](trackingmultipleagents.py)

This lab tracks two indistinguishable agents with joint HMM filtering and smoothing.

## Run

Start in the `lab05` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy matplotlib
python trackingmultipleagents.py
```

Choose one of the three scenarios and compare the filtered and smoothed paths. The filter uses observations up through the current step. The smoother uses the complete sequence.
