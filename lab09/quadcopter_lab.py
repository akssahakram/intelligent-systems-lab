"""Option 1: temporal maneuver recognition on the supplied synthetic flights.

Install: python -m pip install torch numpy pandas scikit-learn matplotlib streamlit
Dashboard: python -m streamlit run quadcopter_lab.py
Run:     python quadcopter_lab.py
Place quadcopter_option1_sequences.csv beside this file, or pass --sequences PATH.
Results go to --output (default: lab_results in the current directory).
The raw-flight CSV includes transition bridges and is optional for this lab.
Each target describes a complete 20-observation maneuver window at 10 Hz.
"""
import argparse
import copy
import random
from functools import partial
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = "x y z vx vy vz roll pitch yaw p q r".split()
LABELS = ["STRAIGHT", "TURN_ENTRY", "STEADY_TURN", "TURN_EXIT", "S_TURN"]
IDS = list(range(len(LABELS)))
FLIGHTS = {"train": 28, "validation": 6, "test": 6}
COLUMNS = [f"t{t:02d}_{f}" for t in range(20) for f in FEATURES]
META = "sample_id flight_id split window_order start_time_s end_time_s label class_id".split()


def load_windows(path):
    df = pd.read_csv(path, usecols=META + COLUMNS)
    if df[META].isna().any().any() or df.sample_id.duplicated().any():
        raise ValueError("Missing metadata or duplicate sample ID.")
    if set(df.split) != set(FLIGHTS) or df.groupby("flight_id").split.nunique().max() != 1:
        raise ValueError("Unexpected split labels or a flight shared across splits.")
    if not df.class_id.map(dict(enumerate(LABELS))).equals(df.label):
        raise ValueError("Class IDs and maneuver labels disagree.")
    if df.duplicated(["flight_id", "window_order"]).any():
        raise ValueError("Duplicate window order within a flight.")
    counts = pd.crosstab(df.split, df.label).reindex(index=FLIGHTS, columns=LABELS)
    flight_counts = pd.crosstab(df.flight_id, df.label)
    if not flight_counts.eq(9).all().all():
        raise ValueError("Expected nine examples per class in each flight.")
    print("Class counts by split\n", counts)
    x, y, meta = {}, {}, {}
    for split, flights in FLIGHTS.items():
        rows = df.loc[df.split == split]
        x[split] = rows[COLUMNS].to_numpy(dtype=np.float32).reshape(-1, 20, 12)
        if rows.flight_id.nunique() != flights or x[split].shape != (45 * flights, 20, 12):
            raise ValueError(f"Unexpected number of flights or sequences in {split}.")
        if not np.isfinite(x[split]).all():
            raise ValueError(f"Nonfinite measurement in {split}.")
        y[split] = rows.class_id.to_numpy(dtype=np.int64)
        meta[split] = rows[META].reset_index(drop=True)
        print(f"X_{'val' if split == 'validation' else split}: {x[split].shape}")
    scaler = StandardScaler().fit(x["train"].reshape(-1, 12))
    datasets = {}
    for split, windows in x.items():
        scaled = scaler.transform(windows.reshape(-1, 12)).reshape(windows.shape)
        datasets[split] = TensorDataset(torch.from_numpy(scaled), torch.from_numpy(y[split]))
    return datasets, counts, meta["test"], x["test"]


def dense_layers(inputs, widths):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(inputs, width), nn.ReLU()])
        inputs = width
    return [*layers, nn.Linear(inputs, len(LABELS))]


class CurrentMLP(nn.Sequential):
    def __init__(self, widths=(32,)):
        super().__init__(*dense_layers(12, widths))

    def forward(self, x):
        return super().forward(x[:, -1, :])


class FlattenedMLP(nn.Sequential):
    def __init__(self, widths=(32,)):
        super().__init__(nn.Flatten(), *dense_layers(240, widths))


def mlp_layouts(depth_text, width, custom_text):
    def integers(text, low, high):
        try:
            values = tuple(int(part.strip()) for part in text.split(",")) if text.strip() else ()
        except ValueError:
            raise ValueError("Enter whole numbers separated by commas.") from None
        if any(not low <= value <= high for value in values):
            raise ValueError(f"Each value must be between {low} and {high}.")
        return values

    layouts = [(width,) * depth for depth in integers(depth_text, 0, 8)]
    custom = integers(custom_text, 1, 512)
    if len(custom) > 8:
        raise ValueError("Custom networks support up to eight hidden layers.")
    return tuple(dict.fromkeys([(), (32,), *layouts, custom]))


class TemporalCNN(nn.Module):
    """Slide a shared five-step filter over time, then compare early and late responses."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_channels=12, out_channels=32, kernel_size=5),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),  # Four ordered regions preserve coarse timing.
            nn.Flatten(),
            nn.Linear(32 * 4, 5),
        )

    def forward(self, x):
        return self.network(x.transpose(1, 2))  # Conv1d expects (batch, channels, time).


class ManeuverLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(12, 32, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(32, 5)

    def forward(self, x):
        # Omitting initial states starts every window with zero hidden and cell states.
        outputs, _ = self.lstm(x)
        return self.classifier(outputs[:, -1, :])


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    predictions, total = [], 0.0
    for x, y in loader:
        logits = model(x)
        total += criterion(logits, y).item() * len(y)
        predictions.append(logits.argmax(dim=1))
    return total / len(loader.dataset), torch.cat(predictions).numpy()


def train(model, data, seed, on_epoch=None):
    generator = torch.Generator().manual_seed(seed)
    batches = DataLoader(data["train"], 64, shuffle=True, generator=generator)
    validation = DataLoader(data["validation"], 64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    history = []
    for epoch in range(1, 31):
        model.train()
        total = 0.0
        for x, y in batches:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        train_loss = total / len(batches.dataset)
        val_loss, pred = evaluate(model, validation, criterion)
        val_acc = np.mean(pred == validation.dataset.tensors[1].numpy())
        history.append((epoch, train_loss, val_loss, val_acc))
        if on_epoch is not None:
            on_epoch(history)
        print(f"  {epoch:2d}  train={train_loss:.4f}  val={val_loss:.4f}  val_acc={val_acc:.3f}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= 4:
            break
    model.load_state_dict(best_weights)
    return pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss", "val_accuracy"]), best_epoch


def maneuver_matrix_figure(matrix, model_name):
    """One row per true maneuver. Diagonal percentages are per-class recall."""
    totals = matrix.sum(axis=1, keepdims=True)
    fractions = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    recall = fractions.diagonal()
    present = totals[:, 0] > 0
    best, worst = recall[present].max(), recall[present].min()
    ranks = []
    for i, label in enumerate(LABELS):
        if not present[i]:
            rank = "no examples"
        elif np.isclose(best, worst):
            rank = "tied"
        elif np.isclose(recall[i], best):
            rank = "best recall"
        elif np.isclose(recall[i], worst):
            rank = "lowest recall"
        else:
            rank = ""
        ranks.append(f"{label}  ·  {rank}" if rank else label)

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set(xticks=IDS, xticklabels=LABELS, yticks=IDS, yticklabels=ranks,
           ylabel="Actual maneuver", xlabel="Predicted maneuver",
           title=f"{model_name} · held-out test flights")
    for i in IDS:
        for j in IDS:
            percent = f"{fractions[i, j]:.1%}" if present[i] else "—"
            ax.text(j, i, f"{matrix[i, j]}\n{percent}", ha="center", va="center",
                    color="white" if fractions[i, j] > 0.55 else "#142438",
                    fontweight="bold" if i == j else "normal")
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right")
    return fig


def maneuver_comparison(meta, details):
    names = ["Current MLP", "Flattened MLP", "LSTM"]
    correct = meta[names].eq(meta.class_id, axis="index")
    table = correct.groupby(meta.label).mean().T[LABELS].copy()
    table.columns.name = None
    table["Accuracy"] = correct.mean()
    table["Training (s)"] = details.loc[names, "Training (s)"]
    return table


def make_plots(folder, hist, epoch, scores, matrix, windows, meta):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(hist.epoch, hist.train_loss, label="Train")
    ax.plot(hist.epoch, hist.val_loss, label="Validation")
    ax.axvline(epoch, linestyle=":", color="black", label=f"Best epoch ({epoch})")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="LSTM learning history")
    ax.legend()
    save(fig, "loss.png")

    for name, filename in [("Current MLP", "current_mlp_confusion.png"),
                           ("Flattened MLP", "flattened_mlp_confusion.png"),
                           ("LSTM", "confusion.png")]:
        counts = matrix if name == "LSTM" else confusion_matrix(meta.class_id, meta[name], labels=IDS)
        save(maneuver_matrix_figure(counts, name), filename)

    # Flight-level extrema show the observed spread across independent test flights.
    correct = meta[scores.index].eq(meta.class_id, axis="index")
    by_flight = correct.groupby(meta.flight_id).mean()
    low, high = by_flight.min(), by_flight.max()
    y = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(11, max(4, 0.65 * len(scores) + 1.8)))
    errors = np.maximum(0, np.vstack((scores.accuracy - low, high - scores.accuracy)))
    ax.barh(y + 0.18, scores.accuracy, height=0.30, color="#2878B5", label="Accuracy",
            xerr=errors, ecolor="#18202A", capsize=4)
    ax.barh(y - 0.18, scores.macro_f1, height=0.30, color="#EA8217", label="Macro-F1")
    ax.set(yticks=y, yticklabels=scores.index, xlim=(0, 1.015),
           xlabel="Score", title="Performance on held-out flights")
    # Align value labels in a separate column so they never cover a short error bar.
    transform = ax.get_yaxis_transform()
    ax.text(1.02, 1.02, "Accuracy [flight min–max]", transform=ax.transAxes, fontsize=9)
    for i, model in enumerate(scores.index):
        ax.text(1.02, i + 0.18,
                f"{scores.at[model, 'accuracy']:.1%}  [{low[model]:.1%}–{high[model]:.1%}]",
                transform=transform, va="center", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "comparison.png")
    by_flight.to_csv(folder / "accuracy_by_test_flight.csv")

    fig, axes = plt.subplots(5, 2, figsize=(9, 10), sharex=True, sharey="col")
    for cls, name in enumerate(LABELS):
        window = windows[np.flatnonzero(meta.class_id.to_numpy() == cls)[0]]
        for col, feature in enumerate(["roll", "r"]):
            axes[cls, col].plot(np.arange(20) / 10, window[:, FEATURES.index(feature)])
        axes[cls, 0].set_ylabel(name)
    axes[0, 0].set_title("Roll (rad)")
    axes[0, 1].set_title("Yaw rate (rad/s)")
    fig.supxlabel("Seconds from oldest observation (newest at 1.9 s)")
    save(fig, "temporal_examples.png")

    flight = meta.sort_values(["flight_id", "window_order"])
    flight = flight.loc[flight.flight_id == flight.flight_id.iloc[0]]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.scatter(flight.end_time_s, flight.class_id, s=75, facecolors="none",
               edgecolors="black", label="True")
    ax.scatter(flight.end_time_s, flight["LSTM"], s=25, marker="x", label="LSTM")
    ax.set(yticks=IDS, yticklabels=LABELS, xlabel="Window end time (s)",
           title=f"Test flight {flight.flight_id.iloc[0]} · one prediction per maneuver window")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "timeline.png")


def describe_errors(matrix):
    errors = [(int(matrix[i, j]), LABELS[i], LABELS[j]) for i in IDS for j in IDS
              if i != j and matrix[i, j]]
    if not errors:
        return "All test windows were classified correctly."
    return "Observed errors (true → predicted, count): " + ", ".join(
        f"{a} → {b} ({n})" for n, a, b in sorted(errors, reverse=True)) + "."


def run_lab(data_bundle, out, seed, progress=None, layouts=((), (32,))):
    data, counts, meta, windows = data_bundle
    meta = meta.copy()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "class_counts.csv")
    models, histories, epochs = {}, {}, {}
    architectures = {"Current MLP": CurrentMLP, "LSTM": ManeuverLSTM,
                     "Flattened MLP": FlattenedMLP, "Temporal CNN": TemporalCNN}
    for widths in layouts:
        if widths == (32,):
            continue
        suffix = "-".join(map(str, widths)) or "linear"
        for base, constructor in [("Current MLP", CurrentMLP), ("Flattened MLP", FlattenedMLP)]:
            architectures[f"{base} ({suffix})"] = partial(constructor, widths)
    stats = {}
    for name, architecture in architectures.items():
        torch.manual_seed(seed)
        model = architecture()
        print(f"\nTraining {name}")
        display_seconds = 0.0

        def report_progress(rows):
            nonlocal display_seconds
            before = perf_counter()
            progress(name, rows)
            display_seconds += perf_counter() - before

        started = perf_counter()
        histories[name], epochs[name] = train(
            model, data, seed, report_progress if progress else None)
        stats[name] = {"Training (s)": perf_counter() - started - display_seconds,
                       "Parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "Epochs": len(histories[name]), "Best validation loss": histories[name].val_loss.min()}
        models[name] = model
        print(f"Restored epoch {epochs[name]}")
        torch.save(model.state_dict(), out / f"{name}_best.pt")
        histories[name].to_csv(out / f"{name}_history.csv", index=False)

    target = meta.class_id.to_numpy()
    scores, matrices = {}, {}
    test = DataLoader(data["test"], batch_size=64)
    for name, model in models.items():
        _, pred = evaluate(model, test, nn.CrossEntropyLoss())
        meta[name] = pred
        report = classification_report(target, pred, labels=IDS, target_names=LABELS,
                                       output_dict=True, zero_division=0)
        per_class = pd.DataFrame([report[label] for label in LABELS], index=LABELS)
        f1 = per_class["f1-score"]
        for kind, value in [("Strongest", f1.max()), ("Weakest", f1.min())]:
            stats[name][kind] = ", ".join(f1.index[np.isclose(f1, value, rtol=0, atol=1e-12)])
            stats[name][kind + " F1"] = value
        macro = report["macro avg"]
        scores[name] = dict(accuracy=np.mean(pred == target), macro_precision=macro["precision"],
                            macro_recall=macro["recall"], macro_f1=macro["f1-score"])
        matrices[name] = confusion_matrix(target, pred, labels=IDS)
        table = pd.DataFrame(matrices[name], index=LABELS, columns=LABELS)
        print(f"\n{name}\n{per_class.round(3)}\nConfusion counts (rows=true)\n{table}")
        per_class.to_csv(out / f"{name}_per_class.csv")
        table.to_csv(out / f"{name}_confusion.csv", index_label="true_label")
    scores = pd.DataFrame.from_dict(scores, orient="index")
    details = pd.DataFrame.from_dict(stats, orient="index")
    details.to_csv(out / "network_comparison.csv", index_label="Model")
    maneuver_comparison(meta, details).to_csv(out / "maneuver_model_comparison.csv", index_label="Model")
    print(details.to_string())
    print("\nTest scores\n", scores.round(4))
    scores.to_csv(out / "test_scores.csv", index_label="model")
    meta.sort_values(["flight_id", "window_order"]).to_csv(out / "test_predictions.csv", index=False)
    make_plots(out, histories["LSTM"], epochs["LSTM"], scores, matrices["LSTM"], windows, meta)
    reflection = "\n\n".join([
        "1. Each label describes a pattern over 20 observations with 12 features each. "
        "One snapshot cannot show whether bank and yaw-rate magnitude rose or fell.",
        "2. The LSTM updates two learned 32-value vectors per step. The cell state c_t carries "
        "memory and the hidden state h_t exposes information for the next step and readout. "
        "A separate linear layer maps the final hidden state to five maneuver scores.",
        "3. Current MLP. " + describe_errors(matrices["Current MLP"]) +
        " The four turning classes have overlapping final bank angles and yaw rates. "
        "The snapshot omits the preceding rise, plateau, decline or sign reversal.",
        "4. LSTM. " + describe_errors(matrices["LSTM"]),
        f"5. On the same histories the flattened MLP scored {scores.loc['Flattened MLP', 'macro_f1']:.3f} "
        f"macro-F1, the temporal CNN scored {scores.loc['Temporal CNN', 'macro_f1']:.3f}, "
        f"and the LSTM scored {scores.loc['LSTM', 'macro_f1']:.3f}. "
        "A flattened MLP can compare fixed time positions directly. The CNN shares a five-step filter bank across time and keeps four ordered regions. An LSTM reuses learned "
        "updates across steps. The ranking can change on a fixed window. "
        "These scores describe this synthetic dataset."
    ])
    print("\nReflection\n" + reflection)
    (out / "reflection.txt").write_text(reflection + "\n", encoding="utf-8")


    return scores, histories, epochs, meta, reflection, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=Path, default=Path(__file__).resolve().with_name(
        "quadcopter_option1_sequences.csv"))
    parser.add_argument("--output", type=Path, default=Path("lab_results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_lab(load_windows(args.sequences), args.output, args.seed)


def load_raw_flights(source):
    columns = ["flight_id", "split", "time_s", "record_type", "label", "window_id", *FEATURES]
    rows = pd.read_csv(source, usecols=columns)
    if rows.empty or rows[["flight_id", "split", "record_type", "label"]].isna().any().any():
        raise ValueError("The raw CSV needs flight IDs, split names and record labels.")
    if not np.isfinite(rows[["time_s", *FEATURES]].to_numpy(dtype=float)).all():
        raise ValueError("Times and measurements must be finite numbers.")
    if rows.duplicated(["flight_id", "time_s"]).any():
        raise ValueError("Each flight needs a unique timestamp for each measurement.")
    return rows.sort_values(["flight_id", "time_s"]).reset_index(drop=True)


def raw_flight_view(st, alt, rows):
    st.subheader("Raw flight explorer")
    split_col, flight_col = st.columns(2)
    split = split_col.selectbox("Flight split", rows.split.unique(), key="raw_split")
    subset = rows.loc[rows.split == split]
    flight_id = flight_col.selectbox("Flight", subset.flight_id.unique(), key="raw_flight")
    flight = subset.loc[subset.flight_id == flight_id]
    st.caption(f"{len(flight):,} measurements · {flight.window_id.nunique()} maneuver windows · "
               f"{flight.record_type.eq('TRANSITION').sum()} transition samples")
    first, last = float(flight.time_s.iloc[0]), float(flight.time_s.iloc[-1])
    if first < last:
        start, end = st.slider("Time range (s)", first, last, (first, last), step=0.1,
                               key=f"raw_time_{flight_id}")
        flight = flight.loc[flight.time_s.between(start, end)]
    if flight.empty:
        st.info("Widen the time range to include a measurement.")
        return
    colors = alt.Scale(domain=LABELS + ["TRANSITION"],
                       range=["#2563eb", "#b45309", "#08795d", "#bc3872", "#7045ab", "#929aa4"])
    color = alt.Color("label:N", title="Recorded maneuver", scale=colors)
    tooltip = ["time_s:Q", "label:N", "x:Q", "y:Q", "z:Q"]
    base = alt.Chart(flight).encode(
        x=alt.X("x:Q", title="x (m)", scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", title="y (m)", scale=alt.Scale(zero=False)))
    path = base.mark_line(color="#64748b", strokeWidth=1).encode(order="time_s:Q")
    points = base.mark_circle(size=16).encode(color=color, tooltip=tooltip)
    st.altair_chart((path + points).properties(title="Ground track", height=350).interactive(),
                    width="stretch")

    units = ["m"] * 3 + ["m/s"] * 3 + ["rad"] * 3 + ["rad/s"] * 3
    selected = st.multiselect("Sensor traces", FEATURES, default=["z", "roll", "r"])
    for channel in selected:
        chart = alt.Chart(flight).encode(
            x=alt.X("time_s:Q", title="Flight time (s)", scale=alt.Scale(zero=False)),
            y=alt.Y(f"{channel}:Q", title=f"{channel} ({units[FEATURES.index(channel)]})",
                    scale=alt.Scale(zero=False)))
        trace = chart.mark_line(color="#64748b", strokeWidth=1)
        samples = chart.mark_circle(size=10).encode(color=alt.Color("label:N", scale=colors, legend=None),
                                                     tooltip=["time_s:Q", "label:N", f"{channel}:Q"])
        st.altair_chart((trace + samples).properties(height=150), width="stretch")
    with st.expander("Raw measurements in this time range"):
        st.dataframe(flight, hide_index=True)


def dashboard():
    import io
    import tempfile
    import zipfile

    import altair as alt
    import streamlit as st

    st.set_page_config(page_title="Quadcopter maneuver lab", page_icon="🚁", layout="wide")
    st.title("Quadcopter maneuver lab")
    folder = Path(__file__).resolve().parent
    view = st.sidebar.radio("Workspace", ["Maneuver classification", "Raw flight explorer"])
    seq_upload = st.sidebar.file_uploader("Sequence CSV", type="csv")
    raw_upload = st.sidebar.file_uploader("Raw flights CSV", type="csv")
    raw = view == "Raw flight explorer"
    source = raw_upload if raw else seq_upload
    filename = "quadcopter_option1_raw_flights.csv" if raw else "quadcopter_option1_sequences.csv"
    if source is None:
        source = folder / filename
        if not source.is_file():
            st.info(f"Upload {filename} in the sidebar or place it beside the script.")
            return
        source_key = (str(source), source.stat().st_mtime_ns, source.stat().st_size)
    else:
        source_key = source.file_id
        source.seek(0)

    state = st.session_state
    if raw:
        if state.get("raw_key") != source_key:
            try:
                state.raw_rows = load_raw_flights(source)
            except (OSError, ValueError, KeyError) as error:
                message = ("Choose quadcopter_option1_raw_flights.csv in Raw flights CSV."
                           if "Usecols" in str(error) else str(error))
                st.error(message)
                return
            state.raw_key = source_key
        raw_flight_view(st, alt, state.raw_rows)
        return
    if state.get("source_key") != source_key:
        try:
            bundle = load_windows(source)
        except (OSError, ValueError, KeyError) as error:
            if "Usecols" in str(error):
                st.error("Choose quadcopter_option1_sequences.csv in Sequence CSV. "
                         "To visualize raw data, select Raw flight explorer and use Raw flights CSV.")
            else:
                st.error(f"Could not load the sequence CSV. {error}")
            return
        state.bundle, state.source_key = bundle, source_key
        state.pop("run", None)
    datasets, counts, _, windows = state.bundle
    seed = st.sidebar.number_input("Random seed", 0, 2**32 - 1, 42)
    with st.sidebar.expander("MLP hidden layers", expanded=True):
        width = st.number_input("Neurons per hidden layer", 1, 512, 32)
        depths = st.text_input("Depths to compare", "0,1", help="Example: 0,1,2,3")
        custom = st.text_input("Custom neurons per layer", "", placeholder="32,16,8")
        st.caption("Applied to both MLP inputs. Every run includes zero hidden layers and "
                   "the lab reference of one 32-neuron layer. Duplicate layouts run once.")
        try:
            layouts = mlp_layouts(depths, width, custom)
        except ValueError as error:
            st.error(str(error))
            layouts = None
    start = st.sidebar.button("Train models", type="primary", disabled=layouts is None)
    st.sidebar.caption("CPU · Adam · batch size 64 · up to 30 epochs · patience 4")
    for slot, (split, flights) in zip(st.columns(3), FLIGHTS.items()):
        slot.metric(f"{split.title()} windows", f"{len(datasets[split]):,}")
        slot.caption(f"{flights} flights · 20 steps × 12 features")

    if start:
        status = st.empty()
        live = st.empty()

        def progress(name, rows):
            epoch, _, loss, accuracy = rows[-1]
            status.write(f"**{name}** · epoch {epoch}/30 · validation loss {loss:.4f} · "
                         f"validation accuracy {accuracy:.1%}")
            if epoch == 1 or epoch % 3 == 0:
                frame = pd.DataFrame(rows, columns=["Epoch", "Training", "Validation", "Accuracy"])
                live.line_chart(frame, x="Epoch", y=["Training", "Validation"], height=230)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            result = run_lab(state.bundle, path, seed, progress, layouts)
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
                for item in sorted(path.iterdir()):
                    package.write(item, item.name)
            # Keep results and the two static figures once per run.
            state.comparison_version = 3
            state.run = (seed, result, archive.getvalue(),
                         (path / "temporal_examples.png").read_bytes(),
                         (path / "comparison.png").read_bytes())
        live.empty()
        status.empty()

    with st.expander("How the models use flight history", expanded="run" not in state):
        st.markdown(
            "| Model | Observations per prediction | How it uses the measurements |\n"
            "|---|---|---|\n"
            "| Current MLP (baseline) | Final step, 12 values | Combines sensors at one instant. |\n"
            "| Flattened MLP | All 20 steps, 240 values | Reads the ordered window in one pass. "
            "Separate weights can compare early and late measurements. |\n"
            "| Temporal CNN | All 20 steps, 12 channels | Slides the same five-step filters over time. "
            "Pools responses into four ordered regions. |\n"
            "| LSTM (recurrent network) | All 20 steps, 12 channels | Updates memory at each step "
            "and classifies from the final hidden state. |"
        )
        st.caption("Compare the two MLPs to study the value of history. Compare the three "
                   "full-window models to study how each processes the same evidence.")
    if "run" not in state or state.get("comparison_version") != 3:
        st.subheader("Class distribution")
        st.dataframe(counts)
        st.info("Select Train models to compare the snapshot baseline and all three sequence models.")
        return

    run_seed, (scores, histories, epochs, meta, reflection, details), archive, examples, comparison = state.run
    st.sidebar.caption(f"Displayed run · seed {run_seed}")
    st.sidebar.download_button("Download all results", archive, "quadcopter_results.zip",
                               "application/zip")
    section = st.radio("View", ["Overview", "Training", "Evaluation", "Flight explorer", "Reflection"],
                       horizontal=True, label_visibility="collapsed")
    if section == "Overview":
        st.subheader("Which model recognizes each maneuver best?")
        table = maneuver_comparison(meta, details)
        formats = {"Accuracy": "{:.1%}", "Training (s)": "{:.2f}"}
        for label in LABELS:
            best = table[label].max()
            formats[label] = lambda value, best=best: f"{value:.1%}" + (" ★" if value == best else "")
        st.dataframe(table.style.format(formats).highlight_max(
            subset=LABELS, props="font-weight: bold; background-color: #d4eddf; color: #123b27;"))
        st.caption("★ Highest recall for that maneuver, including ties. Each class has 54 test "
                   "windows. Both MLPs use one 32-neuron hidden layer. Time includes training "
                   "and per-epoch validation.")
        st.image(comparison)
        st.caption("Accuracy bars show the overall test score. Capped error bars span the observed "
                   "minimum and maximum accuracy across the six test flights.")
        st.subheader("Held-out test performance")
        st.dataframe(scores.style.format("{:.1%}"))
        st.subheader("Smallest trained network")
        smallest = details.Parameters.idxmin()
        row = details.loc[smallest]
        st.write(f"**{smallest}** · {row.Parameters:,} trainable parameters · "
                 f"{row['Training (s)']:.2f} s training · {scores.loc[smallest, 'accuracy']:.1%} accuracy")
        st.write(f"Highest test F1: **{row.Strongest}** ({row['Strongest F1']:.3f}). "
                 f"Lowest test F1: **{row.Weakest}** ({row['Weakest F1']:.3f}).")
        st.subheader("Network size, training time and maneuver scores")
        st.caption("Times include training and per-epoch validation on this CPU. "
                   "Class rankings use held-out per-class F1 and include ties.")
        st.dataframe(details.sort_values("Parameters"))
        st.subheader("Class distribution")
        st.dataframe(counts)
        st.caption("All models use identical flight splits. Scaling uses the training flights only.")
        return
    if section == "Reflection":
        st.subheader("Lab reflection")
        for paragraph in reflection.split("\n\n"):
            st.write(paragraph)
        return

    name = st.selectbox("Model", list(scores.index), index=1)
    if section == "Training":
        h = histories[name]
        best = epochs[name]
        st.subheader(f"{name} learning history")
        st.caption(f"Restored epoch {best} of {len(h)} · minimum validation loss "
                   f"{h.val_loss.min():.4f}")
        long = h.melt("epoch", ["train_loss", "val_loss"], var_name="Split", value_name="Loss")
        curves = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("epoch:Q", title="Epoch"), y="Loss:Q", color="Split:N",
            tooltip=["epoch", "Split", "Loss"])
        marker = alt.Chart(pd.DataFrame({"best": [best]})).mark_rule(strokeDash=[4, 4]).encode(x="best:Q")
        st.altair_chart(curves + marker, use_container_width=True)
        st.dataframe(h, hide_index=True)
        return
    if section == "Evaluation":
        truth, pred = meta.class_id, meta[name]
        row = details.loc[name]
        st.subheader("Maneuver confusion matrices")
        st.caption("Each row is an actual maneuver. Cells show counts and percentages of that row. "
                   "The diagonal gives recall. The labels mark the highest and lowest recall.")
        names = ["Current MLP", "Flattened MLP", "LSTM"]
        if name not in names:
            names.append(name)
        for model_name in names:
            counts = confusion_matrix(truth, meta[model_name], labels=IDS)
            fig = maneuver_matrix_figure(counts, model_name)
            try:
                st.pyplot(fig)
            finally:
                plt.close(fig)
        st.caption(f"{row.Parameters:,} parameters · {row['Training (s)']:.2f} s training")
        st.subheader("Test metrics")
        st.dataframe(scores.loc[[name]].style.format("{:.1%}"))
        report = classification_report(truth, pred, labels=IDS, target_names=LABELS,
                                       output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]]
                     .style.format({"support": "{:.0f}"}))
        return

    flights = sorted(meta.flight_id.unique())
    flight_id = st.selectbox("Test flight", flights)
    flight = meta.loc[meta.flight_id == flight_id].sort_values("window_order").copy()
    flight["Predicted"] = flight[name].map(dict(enumerate(LABELS)))
    flight["True"] = flight.label
    timeline = flight.melt(["end_time_s", "window_order"], ["True", "Predicted"],
                           var_name="Series", value_name="Maneuver")
    st.subheader("Maneuvers over time")
    chart = alt.Chart(timeline).mark_point().encode(
        x=alt.X("end_time_s:Q", title="Window end time (s)", scale=alt.Scale(zero=False)),
        y=alt.Y("Maneuver:N", sort=LABELS), color="Series:N", shape="Series:N",
        size=alt.Size("Series:N", scale=alt.Scale(domain=["True", "Predicted"], range=[150, 45]),
                      legend=None), tooltip=["window_order", "end_time_s", "Series", "Maneuver"])
    st.altair_chart(chart.interactive(), use_container_width=True)
    only_errors = st.checkbox("Show misclassified windows only")
    visible = flight
    if only_errors:
        visible = flight.loc[flight["True"] != flight.Predicted]
    st.dataframe(visible[["window_order", "end_time_s", "True", "Predicted"]], hide_index=True)
    if len(visible):
        order = st.selectbox("Inspect window", visible.window_order.tolist())
        row = visible.loc[visible.window_order == order].iloc[0]
        st.caption(f"True: {row.label} · {name}: {row.Predicted}")
        features = st.multiselect("Measurements", FEATURES, default=["roll", "r"])
        sample = pd.DataFrame(windows[row.name], columns=FEATURES)
        sample.insert(0, "Seconds", np.arange(20) / 10)
        units = ["m"] * 3 + ["m/s"] * 3 + ["rad"] * 3 + ["rad/s"] * 3
        for feature in features:
            st.line_chart(sample, x="Seconds", y=feature,
                          y_label=f"{feature} ({units[FEATURES.index(feature)]})", height=180)
    with st.expander("Roll and yaw-rate examples for all five classes"):
        st.image(examples)


if __name__ == "__main__":
    import sys
    if "streamlit" in sys.modules:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx(suppress_warning=True) is not None:
            dashboard()
        else:
            main()
    else:
        main()
