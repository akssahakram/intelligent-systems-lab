# Lab 11 — Anomaly Detection in a 3-DOF Robotic Arm

[Python implementation](arm_lab.py) · [Tests](test_arm_lab.py) · [Dependencies](requirements.txt)

The goal is to catch more joint drift while preserving performance on the other four fault types. The experiment changes the number of components in a Gaussian mixture model (GMM) and keeps the original ArmLab features and data split.

## Run the experiment

Use Python 3.12. From the repository root, open the lab directory and install the packages.

```bash
cd lab11
python -m pip install -r requirements.txt
```

Place the supplied offline ArmLab HTML file next to `arm_lab.py`. Both `ArmLab_Offline.html` and `ArmLab_Offline(1).html` are recognized. The HTML stays local. Python reads the embedded JSON without running any JavaScript.

```bash
python arm_lab.py --show
```

If your file is elsewhere, pass its path in quotes. Omit `--show` to save the charts without opening windows.

```bash
python arm_lab.py "C:\Users\YourName\Downloads\ArmLab_Offline(1).html" --out lab11_results
```

## What to show during evaluation

| File in `lab11_results` | What to check |
| --- | --- |
| `baseline.png` | Compare K-means, the reference GMM and the autoencoder across five faults. |
| `bic.png` and `bic.csv` | Locate the minimum training BIC and compare it with the original search. |
| `drift.png` | Compare recall for the reference and selected GMM on each fault. |
| `metrics.csv` | Check accuracy, precision, recall, specificity, F1, ROC-AUC, thresholds and confusion counts. |
| `predictions.csv` | Inspect the anomaly score and alarm for each model on each of the 90 test runs. |

## How the comparison works

1. Use the original 240 trajectories, each containing seven windows of 48 standardized features. Fit all models on the first 120 healthy trajectories (840 windows). The code reads the features, run IDs and test labels. It refits the models from scratch.
2. Fit K-means with 10 clusters, diagonal GMMs for K from 1 through 32, and a 48 → 32 → 12 → 32 → 48 autoencoder. The autoencoder reconstructs its own input over the 778 epochs selected in the lab. Each GMM uses 10 initializations, a covariance regularizer of 0.000001 and seed 42.
3. Select the minimum Bayesian information criterion (BIC) on training data, first for K = 1–10 and then for K = 1–32. BIC penalizes extra parameters, so a more complex model needs a better fit to win.
4. Score each window using distance to the nearest centroid, negative log-likelihood, or mean squared reconstruction error. The 90th percentile across the seven windows gives a trajectory score. Each model gets its own cutoff at the 95th percentile of the 30 healthy validation scores. A score above the cutoff triggers an alarm.
5. Evaluate on 30 healthy and 60 faulty test trajectories. Each per-fault row compares 12 faulty runs against the same 30 healthy controls. The no-drift row includes 48 faulty runs and the same controls. These groups overlap.

## Results on the supplied ArmLab data

The training BIC was 24,235.14 at K = 10 and −24,505.69 at K = 24. Expanding the search selected K = 24 without using test labels.

| Test result | K-means | GMM (K = 10) | Autoencoder | GMM (K = 24) |
| --- | ---: | ---: | ---: | ---: |
| Joint vibration | 12/12 | 12/12 | 12/12 | 12/12 |
| Path deviation | 6/12 | 10/12 | 12/12 | 12/12 |
| Speed surge | 5/12 | 12/12 | 11/12 | 12/12 |
| Joint stiction | 12/12 | 12/12 | 12/12 | 12/12 |
| **Joint drift** | 3/12 | **3/12** | 2/12 | **8/12** |
| Healthy false alarms | 1/30 | 3/30 | 0/30 | 0/30 |
| Overall accuracy | 74.44% | 84.44% | 87.78% | 95.56% |

The selected GMM caught six previously missed drift cases and lost one earlier detection. This raised drift recall from 25.00% to 66.67%. Four drift cases remained undetected. The script prints `PASS` only if drift detections increase, all six metrics hold or improve for each non-drift group, and every previously correct non-drift decision stays correct.

## Tests

Run `python -m unittest -v` from this directory. Two unit tests run without the HTML. The third test retrains the models and checks the reference results when exactly one original ArmLab file is in the directory. Different numerical libraries may produce small differences across machines.
