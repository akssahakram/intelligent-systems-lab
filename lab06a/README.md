# Lab 06a — Multiple-Agent Tracking: Particle Filter vs Kalman Filter

[multi_agent_tracker_comparison.py](multi_agent_tracker_comparison.py)

This lab compares particle filtering and Kalman filtering for noisy, unlabelled multi-agent trajectories.

## Run

Start in the `lab06a` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy matplotlib scipy
python multi_agent_tracker_comparison.py
```

Start the live comparison to see both trackers on the same measurements. Reduce the number of particles for a faster run.
