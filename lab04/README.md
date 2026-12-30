# Lab 04 — Viterbi Path Decoding and Path Accuracy Evaluation

[hmm_viterbi_gui.py](hmm_viterbi_gui.py)

Decode the most likely sequence of robot positions from noisy maze observations. Compare the decoded path against the true path as the sensor error probability changes.

## Run

Start in the `lab04` folder with Python 3.12. You need a desktop Python installation with Tkinter.

```bash
python -m pip install numpy matplotlib
python hmm_viterbi_gui.py
```

The dashboard runs Viterbi in log space. Use the batch comparison to see how path accuracy changes with the number of observations and sensor noise.
