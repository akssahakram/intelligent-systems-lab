"""MCT-452 Lab 11. Detect abnormal motion in a three-joint robotic arm."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

FAULTS = ("Healthy", "Joint vibration", "Path deviation", "Speed surge",
          "Joint stiction", "Joint drift")
DRIFT = FAULTS.index("Joint drift")
TRAIN, VALIDATION, TEST = 120, 30, 90
WINDOWS, FEATURES = 7, 48
SEED = 42
METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")


def find_input():
    """Accept downloaded copies such as ArmLab_Offline(1).html."""
    for directory in dict.fromkeys((Path.cwd(), Path(__file__).resolve().parent)):
        files = sorted(directory.glob("ArmLab_Offline*.html"))
        if len(files) == 1:
            return files[0]
        if len(files) > 1:
            raise ValueError("Multiple ArmLab files found. Specify one HTML path.")
    raise ValueError("Supply the path to ArmLab_Offline.html or put it beside arm_lab.py.")


def read_lab(path):
    """Read the numeric data only. Never execute JavaScript from the input."""
    html = path.read_text(encoding="utf-8-sig")
    match = re.search(r"\bconst\s+LAB\s*=\s*(?=\{)", html)
    if not match:
        raise ValueError("This HTML file has no ArmLab LAB object.")
    lab, _ = json.JSONDecoder().raw_decode(html, match.end())
    runs = TRAIN + VALIDATION + TEST
    X = np.asarray(lab["Z"], dtype=float).reshape(runs, WINDOWS, FEATURES)
    y = np.asarray(lab["fault"])
    ids = np.asarray(lab["ids"])
    if not np.isfinite(X).all() or ids.shape != (runs,) or len(set(ids)) != runs:
        raise ValueError("Expected 240 distinct runs with finite window features.")
    if (y.shape != (TEST,) or y.dtype.kind not in "iu" or
            not np.array_equal(np.unique(y), np.arange(len(FAULTS)))):
        raise ValueError("Expected 90 test labels with class codes 0 through 5.")
    return X, y, ids[-TEST:]


def fit_gmms(training):
    """Choose the reference and extended models using training BIC alone."""
    models, bic = [], []
    for k in range(1, 33):
        model = GaussianMixture(n_components=k, covariance_type="diag",
                                reg_covar=1e-6, n_init=10, max_iter=500,
                                random_state=SEED).fit(training)
        models.append(model)
        bic.append(model.bic(training))
    reference = models[np.argmin(bic[:10])]
    selected = models[np.argmin(bic)]
    return reference, selected, np.asarray(bic)


def fit_autoencoder(training):
    # ArmLab chose 778 epochs on its inner training split. Refit on all 120
    # healthy runs. Keep one random stream so each epoch has a fresh shuffle.
    model = MLPRegressor(hidden_layer_sizes=(32, 12, 32), activation="relu",
                         solver="adam", batch_size=64, learning_rate_init=0.001,
                         alpha=0.0001, random_state=np.random.RandomState(SEED))
    for _ in range(778):
        model.partial_fit(training, training)
    return model


def calibrate(window_scores):
    """Reduce seven windows to one score and learn a cutoff on healthy runs."""
    scores = np.percentile(window_scores.reshape(VALIDATION + TEST, WINDOWS), 90, axis=1)
    threshold = np.percentile(scores[:VALIDATION], 95)
    test_scores = scores[VALIDATION:]
    return threshold, test_scores, test_scores > threshold


def run_models(X):
    train = X[:TRAIN].reshape(-1, FEATURES)
    unseen = X[TRAIN:].reshape(-1, FEATURES)
    # One CPU thread avoids oversubscribing small matrix operations.
    with threadpool_limits(limits=1):
        print("Fitting K-means and 32 diagonal Gaussian mixture models...", flush=True)
        km = KMeans(n_clusters=10, n_init=30, max_iter=300, random_state=SEED).fit(train)
        ref, best, bic = fit_gmms(train)
        print(f"Minimum training BIC at K = {best.n_components}. Fitting autoencoder...",
              flush=True)
        ae = fit_autoencoder(train)
        # Higher scores always mean a more unusual window.
        scores = {
            "K-means": km.transform(unseen).min(axis=1),
            "Reference GMM": -ref.score_samples(unseen),
            "Autoencoder": np.mean((ae.predict(unseen) - unseen)**2, axis=1),
            "Selected GMM": -best.score_samples(unseen),
        }
    return {name: calibrate(s) for name, s in scores.items()}, bic


def metrics(actual, predicted, scores):
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    return dict(accuracy=(tp + tn) / len(actual), precision=tp / max(1, tp + fp),
                recall=tp / (tp + fn), specificity=tn / (tn + fp),
                f1=2 * tp / (2 * tp + fp + fn), roc_auc=roc_auc_score(actual, scores),
                tp=tp, fp=fp, tn=tn, fn=fn)


def evaluate(results, y):
    # Each individual fault is compared with the same healthy controls.
    masks = {"All": np.ones(len(y), dtype=bool), "Without drift": y != DRIFT}
    for code, name in enumerate(FAULTS[1:], start=1):
        masks[name] = (y == 0) | (y == code)
    table = {}
    for name, (threshold, scores, flags) in results.items():
        table[name] = {}
        for group, mask in masks.items():
            row = metrics(y[mask] != 0, flags[mask], scores[mask])
            table[name][group] = dict(model=name, group=group, threshold=threshold, **row)
    return table


def audit(results, table, y):
    """Check every non-drift group and every previously correct non-drift case."""
    ref, best = table["Reference GMM"], table["Selected GMM"]
    before, after = results["Reference GMM"][2], results["Selected GMM"][2]
    drops = []
    for group in ("Without drift", *FAULTS[1:DRIFT]):
        for metric in METRICS:
            if best[group][metric] + 1e-12 < ref[group][metric]:
                drops.append(f"{group} {metric}")
    lost = (y != DRIFT) & (before == (y != 0)) & (after != before)
    gained_drift = np.count_nonzero((y == DRIFT) & ~before & after)
    lost_drift = np.count_nonzero((y == DRIFT) & before & ~after)
    print(f"Drift detections gained: {gained_drift}, lost: {lost_drift}")
    print("Decreased non-drift metrics:", ", ".join(drops) or "none")
    print("Previously correct non-drift cases lost:", int(lost.sum()))
    return gained_drift > lost_drift and not drops and not lost.any()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(out, results, bic, table, ids, y):
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "bic.csv", [dict(k=k, training_bic=v) for k, v in enumerate(bic, 1)])
    write_csv(out / "metrics.csv", [r for groups in table.values() for r in groups.values()])
    rows = []
    for i, case_id in enumerate(ids):
        row = dict(run=case_id, actual=FAULTS[y[i]])
        for model, (_, scores, flags) in results.items():
            row[model + " score"] = scores[i]
            row[model + " alarm"] = int(flags[i])
        rows.append(row)
    write_csv(out / "predictions.csv", rows)


def plot_results(out, table, bic, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ref_k, best_k = np.argmin(bic[:10]) + 1, np.argmin(bic) + 1
    labels = {"K-means": "K-means (10)", "Reference GMM": f"GMM (K = {ref_k})",
              "Autoencoder": "Autoencoder", "Selected GMM": f"GMM (K = {best_k})"}
    colors = dict(zip(labels, ("#3266bb", "#734ab9", "#008577", "#007769")))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#162338", "font.size": 11})
    for models, title, filename in [
        (["K-means", "Reference GMM", "Autoencoder"], "Fault detection by model", "baseline"),
        (["Reference GMM", "Selected GMM"], "Effect of extending the GMM search", "drift")
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.7), layout="constrained")
        pos = np.arange(len(FAULTS) - 1)
        height = 0.76 / len(models)
        ax.axhspan(DRIFT - 1.47, DRIFT - 0.53, color="#edf2f8", zorder=0)
        for i, model in enumerate(models):
            values = [table[model][name]["recall"] for name in FAULTS[1:]]
            y = pos + (i - (len(models) - 1) / 2) * height
            bars = ax.barh(y, values, height * 0.9, color=colors[model], label=labels[model])
            ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=5, fontsize=10)
        ax.set_yticks(pos, FAULTS[1:])
        ax.invert_yaxis()
        ax.set_xticks(np.arange(0, 1.01, 0.25))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(0, 1.13)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Recall on test trajectories")
        ax.set_title(title, loc="left", weight="bold", pad=36)
        ax.legend(ncol=len(models), loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
        fig.savefig(out / (filename + ".png"), dpi=160)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    k_values = np.arange(1, len(bic) + 1)
    for ax, start, title in zip(axes, (1, max(1, best_k - 3)),
                                ("All candidates", "Detail near the minimum")):
        ax.plot(k_values[start-1:], bic[start-1:], ".-", color="#3266bb")
        for k, model in [(ref_k, "Reference GMM"), (best_k, "Selected GMM")]:
            if k >= start:
                ax.scatter(k, bic[k-1], color=colors[model], zorder=3, s=55,
                           label=f"{model}, K = {k}")
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Gaussian components (K)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Training BIC (lower is better)")
    fig.savefig(out / "bic.png", dpi=160)
    if show:
        plt.show()
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="ArmLab offline HTML file")
    parser.add_argument("--out", type=Path, default=Path("lab11_results"))
    parser.add_argument("--show", action="store_true", help="Also display the charts")
    args = parser.parse_args()
    try:
        X, y, ids = read_lab(args.input or find_input())
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"Cannot load ArmLab data. {error}")

    results, bic = run_models(X)
    table = evaluate(results, y)
    print(f"\n{'Model':<18} {'Accuracy':>10} {'Precision':>10} {'Recall':>10}"
          f" {'F1':>10} {'Drift':>10} {'False alarms':>14}")
    for name, group in table.items():
        all_runs = group["All"]
        drift = group[FAULTS[DRIFT]]
        print(f"{name:<18} {all_runs['accuracy']:10.2%} {all_runs['precision']:10.2%}"
              f" {all_runs['recall']:10.2%} {all_runs['f1']:10.2%}"
              f" {drift['recall']:10.2%} {all_runs['fp']:14d}")
    ok = audit(results, table, y)
    print("Joint drift objective:", "PASS" if ok else "NOT MET")
    export(args.out, results, bic, table, ids, y)
    plot_results(args.out, table, bic, args.show)
    print("Results saved in", args.out.resolve())


if __name__ == "__main__":
    main()
