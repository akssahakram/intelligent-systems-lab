"""Run with: python -m streamlit run bldc_lab.py"""
import copy
import hashlib
import io
import json
import os
import platform
import tempfile
import threading
import random
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["HEALTHY", "MECHANICAL_FAULT", "ELECTRICAL_FAULT"]
CHANNELS = ["Front vibration", "Rear vibration", "Current deviation", "Speed deviation"]
MODELS = ["Flattened MLP", "LSTM", "Transformer"]
SPLITS = ["train", "val", "test"]
NPZ = "bldc_synthetic_sequences.npz"
PACK = "BLDC_Transformer_Fault_Diagnosis_Lab_Pack.zip"
ARCH = {
    "Flattened MLP": "512 → 128 → 64 → 3. ReLU; dropout 0.25 and 0.15.",
    "LSTM": "Two 64-unit layers on 128 × 4 inputs. Final hidden state → 3 logits. Dropout 0.10.",
    "Transformer": "4 → 64 embedding + sinusoidal position. Two pre-norm blocks, four heads, "
                   "128-unit GELU feedforward, dropout 0.10. Mean pooling → 3 logits.",
    "Transformer without PE": "Same encoder with the sinusoidal positional signal disabled."
}
TIMING = "Event timing"
TIMING_ARCH = {
    "Flattened MLP": "Flatten four 69-feature events; dense layers 276 → 128 → 64 → 3.",
    "LSTM": "Four chronological events, each with 69 features; two 64-unit layers and a three-class head.",
    "Transformer": "Four chronological events projected from 69 to 64 features; sinusoidal position, two four-head blocks, mean pooling."
}
TIMING_NOTE = ("Each window supplies four detected sensor events, ordered by time. Each event encodes "
               "its sensor and its signed delay relative to the detected speed event. The networks learn "
               "from these features; no diagnostic delay interval or predicted class is built into the input.")
TIMING_FILE = "bldc_timing_results.zip"
METRICS = ["Accuracy", "Macro precision", "Macro recall", "Macro F1",
           "Parameters", "Training seconds", "Best epoch"]


@st.cache_data(max_entries=2, show_spinner=False)
def read_data(blob, zipped):
    if zipped:
        with zipfile.ZipFile(io.BytesIO(blob)) as pack:
            blob = pack.read(NPZ)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        data = {k: f[k] for k in ["X", "y", "session_id", "rpm", "load", "metadata_json"]}
        data["split"] = {s: f[s + "_idx"] for s in SPLITS}
    x, y, sid = data["X"], data["y"], data["session_id"]
    if x.shape != (7200, 128, 4) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected 7,200 finite float32 windows of shape (128, 4).")
    for k in ["y", "session_id", "rpm", "load"]:
        if data[k].shape != (len(x),) or not np.isfinite(data[k]).all():
            raise ValueError(f"Invalid {k} metadata.")
    if y.dtype.kind not in "iu" or set(y) != {0, 1, 2}:
        raise ValueError("Expected integer targets 0, 1 and 2.")
    sessions, counts = np.unique(sid, return_counts=True)
    if len(sessions) != 900 or not np.all(counts == 8):
        raise ValueError("Expected 900 sessions with eight windows each.")
    groups = pd.DataFrame({k: data[k] for k in ["session_id", "y", "rpm", "load"]})
    if groups.groupby("session_id").nunique().max().max() != 1:
        raise ValueError("Class, RPM and load must be constant within a session.")
    audit(data, data["split"], prescribed=True)
    data["dataset_sha256"] = hashlib.sha256(blob).hexdigest()
    data["meta"] = json.loads(str(data.pop("metadata_json").item()))
    return data


def preview_split(data):
    """Use complete sessions from the official training and validation partitions."""
    rng = np.random.default_rng(17)
    split = data["split"].copy()
    for part, per_class in [("train", 20), ("val", 5)]:
        idx = split[part]
        keep = []
        for label in range(len(CLASSES)):
            sessions = np.unique(data["session_id"][idx[data["y"][idx] == label]])
            keep.extend(rng.choice(sessions, per_class, replace=False))
        split[part] = idx[np.isin(data["session_id"][idx], keep)]
    return split


def audit(data, split, prescribed=False, subset=False):
    y, sid = data["y"], data["session_id"]
    indices = np.concatenate([split[s] for s in SPLITS])
    if subset:
        covered = np.flatnonzero(np.isin(sid, sid[indices]))
    else:
        covered = np.arange(len(y))
    if indices.dtype.kind not in "iu" or not np.array_equal(np.sort(indices), covered):
        raise ValueError("Split indices must cover all windows of the included sessions exactly once.")
    seen, rows = set(), []
    for name, expected in zip(SPLITS, [1680, 360, 360]):
        idx = split[name]
        sessions = set(sid[idx])
        counts = np.bincount(y[idx], minlength=3)
        if seen & sessions or min(counts) == 0 or (prescribed and not np.all(counts == expected)):
            raise ValueError(f"Session overlap, absent class or invalid class counts in {name}.")
        seen.update(sessions)
        rows.append([name, len(sessions), len(idx), *counts])
    return pd.DataFrame(rows, columns=["Split", "Sessions", "Windows", *CLASSES])


def rpm_split(data, bounds):
    sid = data["session_id"]
    sessions, first = np.unique(sid, return_index=True)
    rpm = data["rpm"][first]
    held = (rpm >= bounds[0]) & (rpm <= bounds[1])
    if any(np.bincount(data["y"][first][mask], minlength=3).min() < 2
           for mask in [held, ~held]):
        raise ValueError("Choose an RPM band with sessions of every class inside and outside it.")
    train, val = train_test_split(sessions[~held], test_size=0.15 / 0.85, random_state=17,
                                  stratify=data["y"][first][~held])
    return {s: np.flatnonzero(np.isin(sid, ids))
            for s, ids in zip(SPLITS, [train, val, sessions[held]])}


def positions(rng, label, lo, hi, choices_by_speed):
    # Same sampling rules as the pack generator, with a configurable diagnostic lag.
    while True:
        p = rng.integers(9, 119, size=4).tolist()
        if min(np.diff(sorted(p))) < 7:
            continue
        if label == 0:
            if not any(lo <= p[3] - v <= hi for v in p[:3]):
                return p
            continue
        source = int(rng.integers(0, 2)) if label == 1 else 2
        lag = int(rng.integers(lo, hi + 1))
        p[source] = int(rng.integers(8, 119 - lag))
        p[3] = p[source] + lag
        for c in range(3):
            if c != source:
                p[c] = int(rng.choice(choices_by_speed[p[3]]))
        if len(set(p)) == 4:
            return p


def pulse(t, center, width, channel):
    u = t - float(center)
    if channel < 2:
        return (0.75 * np.exp(-0.5 * (u / width)**2)
                + 0.25 * np.where(u >= 0, np.exp(-u / (2.7 * width)), 0))
    if channel == 2:
        return np.where(u >= 0, np.exp(-u / (3.2 * width)), 0)
    return np.exp(-0.5 * (u / (1.7 * width))**2)


@st.cache_data(max_entries=2, show_spinner=False)
def changed_delay(seed, lo, hi):
    rng = np.random.default_rng(seed)
    x = np.empty((7200, 128, 4), dtype=np.float32)
    t = np.arange(128, dtype=np.float32)
    y = np.repeat(np.arange(3), 2400)
    sid = np.repeat(np.arange(1, 901), 8)
    rpm, load = np.empty(7200, np.float32), np.empty(7200, np.float32)
    choices_by_speed = {
        speed: np.array([i for i in range(8, 120) if abs(i-speed) >= 7 and not lo <= speed-i <= hi])
        for speed in range(8, 120)
    }
    widths = [1.7, 1.7, 2.4, 3.0]
    main = [[pulse(t, center, w, c) for center in range(120)] for c,w in enumerate(widths)]
    distractor = [[pulse(t, center, w*1.2, c) for center in range(120)] for c,w in enumerate(widths)]
    for start in range(0, len(x), 8):
        rpm[start:start+8] = rng.uniform(900, 2400)
        load[start:start+8] = rng.uniform(0.2, 0.8)
        scale = rng.uniform(0.65, 1.05, 4).astype(np.float32)
        bias = rng.normal(0, 0.12, 4).astype(np.float32)
        phase, drift = rng.uniform(0, 2*np.pi, 4), rng.uniform(0.03, 0.10, 4)
        for i in range(start, start + 8):
            p = positions(rng, y[i], lo, hi, choices_by_speed)
            for c in range(4):
                f1, f2 = rng.uniform(0.7, 2.8), rng.uniform(3, 8)
                base = (drift[c] * np.sin(2*np.pi*f1*t/100 + phase[c])
                        + 0.035 * np.sin(2*np.pi*f2*t/100 + phase[c]/2))
                base += bias[c]
                base += rng.normal(0, 0.11 * scale[c], len(t))
                x[i, :, c] = base
            for c in range(4):
                amp = float(rng.uniform(1.75, 2.65) * scale[c])
                sign = float(rng.choice([-1., 1.])) if c >= 2 else 1.
                x[i, :, c] += sign * (amp * main[c][p[c]]).astype(np.float32)
                d = int(rng.integers(8, 120))
                while abs(d - p[c]) < 12:
                    d = int(rng.integers(8, 120))
                amp = float(rng.uniform(0.25, 0.60) * scale[c])
                x[i, :, c] += (amp * distractor[c][d]).astype(np.float32)
            x[i] *= rng.uniform(0.93, 1.07, 4).astype(np.float32)
            x[i] += rng.normal(0, 0.025, x[i].shape).astype(np.float32)
    return dict(X=x, y=y, session_id=sid, rpm=rpm, load=load)


def event_steps(windows):
    """Estimate four pulse times, using only the four traces of each window."""
    centered = windows - np.median(windows, axis=1, keepdims=True)
    vibration = gaussian_filter1d(centered[:, :, :2], 0.7, axis=1, mode="nearest")
    vibration_times = vibration.argmax(axis=1)
    # Signed current pulses have a sharp onset. Compare levels across each boundary.
    current = centered[:, :, 2]
    padded = np.pad(current, ((0, 0), (3, 2)), mode="edge")
    step = sum(padded[:, 3 + i:3 + i + current.shape[1]] - padded[:, i:i + current.shape[1]] for i in range(3))
    current_time = np.abs(step).argmax(axis=1)
    speed = centered[:, :, 3]
    # A narrow and a broad smoother separate the speed transient from slow drift.
    band = (gaussian_filter1d(speed, 2.5, axis=1, mode="nearest") -
            gaussian_filter1d(speed, 12., axis=1, mode="nearest"))
    speed_time = np.abs(band).argmax(axis=1)
    return np.column_stack([vibration_times, current_time, speed_time])

def timing_features(windows):
    """One sensor identity and 65 smooth lag features per event, in time order."""
    times = event_steps(windows)
    lag = times[:, 3:4] - times
    centers = np.arange(-128, 129, 4, dtype=np.float32)
    basis = np.exp(-0.5 * ((lag[:, :, None] - centers) / 3.0) ** 2).astype(np.float32)
    identity = np.broadcast_to(np.eye(4, dtype=np.float32), (len(windows), 4, 4))
    tokens = np.concatenate((identity, basis), axis=-1)
    order = np.argsort(times, axis=1, kind="stable")
    return np.take_along_axis(tokens, order[:, :, None], axis=1)


class LSTM(nn.Module):
    def __init__(self, features=4):
        super().__init__()
        self.rnn = nn.LSTM(features, 64, 2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(64, 3))

    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return self.head(h[-1])


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(64), nn.LayerNorm(64)
        self.attn = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.ff = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1),
                                nn.Linear(128, 64), nn.Dropout(0.1))

    def forward(self, x, maps):
        q = self.n1(x)
        z, weights = self.attn(q, q, q, need_weights=maps, average_attn_weights=False)
        x = x + self.drop(z)
        return x + self.ff(self.n2(x)), weights


class Transformer(nn.Module):
    def __init__(self, use_position=True, steps=128, features=4):
        super().__init__()
        self.embed = nn.Linear(features, 64)
        angle = torch.arange(steps)[:, None] * torch.exp(-np.log(10000.) * torch.arange(0, 64, 2) / 64)
        pe = torch.zeros(steps, 64)
        pe[:, 0::2], pe[:, 1::2] = angle.sin(), angle.cos()
        self.register_buffer("pe", pe)
        self.use_position = use_position
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Sequential(nn.LayerNorm(64))
        self.out = nn.Linear(64, 3)

    def forward(self, x, maps=False):
        x = self.embed(x)
        if self.use_position:
            x = x + self.pe
        weights = []
        for block in self.blocks:
            x, w = block(x, maps)
            if maps:
                weights.append(w)
        logits = self.out(self.head(x).mean(dim=1))
        return (logits, weights) if maps else logits


def model_for(name, steps=128, features=4):
    if name == "Flattened MLP":
        return nn.Sequential(nn.Flatten(), nn.Linear(steps * features, 128), nn.ReLU(), nn.Dropout(.25),
                             nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, 3))
    if name == "LSTM":
        return LSTM(features=features)
    return Transformer(use_position=(name == "Transformer"), steps=steps, features=features)


class WindowDataset(TensorDataset):
    """Fetch a whole mini-batch at once and keep sequential evaluation batches as views."""
    def __init__(self, tensors, ordered):
        super().__init__(*tensors)
        self.ordered = ordered

    def __getitems__(self, indices):
        if self.ordered:
            take = slice(indices[0], indices[-1] + 1)
            return tuple(tensor[take] for tensor in self.tensors)
        take = torch.as_tensor(indices, device=self.tensors[0].device)
        return tuple(tensor.index_select(0, take) for tensor in self.tensors)


def make_loader(tensors, generator=None):
    dataset = WindowDataset(tensors, ordered=generator is None)
    return DataLoader(dataset, 128, shuffle=generator is not None, generator=generator,
                      collate_fn=lambda batch: batch)


def native_bf16(device):
    if device == "cuda":
        return torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    capabilities = getattr(torch.cpu, "get_capabilities", lambda: {})()
    return bool(capabilities.get("amx_bf16") or capabilities.get("avx512_bf16"))


def epoch(model, loader, optimizer=None, bf16=False):
    training = optimizer is not None
    model.train(training)
    x, y = loader.dataset.tensors
    total_loss = x.new_zeros(())
    parts = []
    with torch.enable_grad() if training else torch.inference_mode():
        for xb, yb in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=training and bf16):
                logits = model(xb)
                loss = nn.functional.cross_entropy(logits, yb)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            else:
                parts.append(logits.argmax(1))
            total_loss += loss.detach() * len(yb)
    return total_loss.item() / len(y), torch.cat(parts).cpu().numpy() if parts else None


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(max_entries=8, show_spinner=False)
def signal_figure(windows, labels, indices):
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 2.15 * len(indices)), squeeze=False,
                             constrained_layout=True, sharex=True)
    for row, i in enumerate(indices):
        for c, ax in enumerate(axes[row]):
            ax.plot(np.arange(128)/100, windows[row, :, c], lw=1)
            if row == 0:
                ax.set_title(CHANNELS[c])
            if c == 0:
                ax.set_ylabel(f"{CLASSES[labels[row]]}\nwindow {i}")
    fig.supxlabel("Time (s)"); fig.supylabel("Synthetic feature units")
    return png(fig)


def summaries(rows):
    df = pd.DataFrame(rows)
    group = df.groupby(["Experiment", "Model"], sort=False)[METRICS]
    return group.mean(), group.std()


@st.cache_data(max_entries=12, show_spinner=False)
def comparison_plot(means, stds):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS[:6]):
        vals, sd = means[metric], stds[metric]
        ax.barh(np.arange(len(vals)), vals, color="#367992",
                xerr=sd.fillna(0), capsize=3)
        ax.set(yticks=np.arange(len(vals)), yticklabels=means.index, title=metric)
        for i, (v, s) in enumerate(zip(vals, sd)):
            label = f"{v:.3g}" if np.isnan(s) else f"{v:.3g} ± {s:.2g}"
            ax.text(.02, i, label, transform=ax.get_yaxis_transform(), va="center",
                    bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=1), fontsize=8)
    fig.suptitle("Mean and sample SD across initialization seeds")
    return png(fig)


def fit_one(name, seed, datasets, device, epochs, update, bf16=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = model_for(name, *datasets["train"][0].shape[1:]).to(device)
    generator = torch.Generator().manual_seed(seed)
    train = make_loader(datasets["train"], generator)
    val = make_loader(datasets["val"])
    val_targets = datasets["val"][1].cpu().numpy()
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    best, at, weights = np.inf, 0, None
    history, seconds = [], 0.
    for e in range(1, epochs + 1):
        tic = time.perf_counter()
        tl, _ = epoch(model, train, opt, bf16=bf16)
        vl, pred = epoch(model, val)
        history.append([e, tl, vl, (pred == val_targets).mean()])
        if vl < best:
            best, at, weights = vl, e, copy.deepcopy(model.state_dict())
        seconds += time.perf_counter() - tic
        update(name, seed, history)
        if e - at >= 10:
            break
    model.load_state_dict(weights)
    stats = {"Best epoch": at, "Best val loss": best, "Epochs run": e,
             "Stop reason": "Patience reached" if e-at >= 10 else "Epoch limit",
             "Parameters": sum(p.numel() for p in model.parameters()), "Training seconds": seconds}
    return model, stats, pd.DataFrame(history, columns=["Epoch", "Train loss", "Validation loss", "Val accuracy"])


def attention_examples(model, xt, truth, pred, test_ids, prefix, files, device):
    notes = []
    for kind, mask in [("correct", truth == pred), ("incorrect", truth != pred)]:
        hits = np.flatnonzero(mask)
        if not len(hits):
            notes.append(f"No {kind} test prediction in this run.")
            continue
        i = hits[0]
        with torch.inference_mode():
            _, maps = model(xt[i:i+1].to(device), maps=True)
        title = f"{kind} · window {test_ids[i]} · true {CLASSES[truth[i]]} · predicted {CLASSES[pred[i]]}"
        notes.append(title)
        for layer, weights in enumerate(maps, 1):
            heads = weights[0].cpu().numpy()
            fig, axes = plt.subplots(2, 2, figsize=(8, 7), constrained_layout=True)
            for h, ax in enumerate(axes.flat):
                im = ax.imshow(heads[h], origin="lower", cmap="viridis", vmin=0, vmax=heads.max())
                ax.set(title=f"Head {h+1}", xlabel="Key time step", ylabel="Query time step")
                if xt.shape[1] == 4:
                    order = xt[i, :, :4].argmax(dim=1).cpu().tolist()
                    labels = [["Front", "Rear", "Current", "Speed"][j] for j in order]
                    ax.set(xticks=range(4), xticklabels=labels, yticks=range(4), yticklabels=labels,
                           xlabel="Key event", ylabel="Query event")
            fig.colorbar(im, ax=axes.ravel().tolist(), label="Attention weight")
            fig.suptitle(f"Layer {layer} · {title}", fontsize=10)
            files[f"{prefix}/attention_{kind}_layer_{layer}.png"] = png(fig)
    files[f"{prefix}/attention_examples.txt"] = "\n".join(notes)


@st.cache_resource(show_spinner=False)
def training_lock():
    return threading.Lock()


def experiment_fingerprint(data, split, experiment, epochs, device, bf16=False):
    # Bump the protocol version if the model, training, or exported run format changes.
    cpu = getattr(torch.cpu, "get_capabilities", lambda: {})().get("cpu_name") or platform.processor()
    hardware = torch.cuda.get_device_name() if device == "cuda" else cpu
    config = [3, experiment, epochs, bf16, device, hardware, torch.get_num_threads(), torch.__version__,
              torch.version.cuda, torch.backends.cudnn.version(), np.__version__, platform.system()]
    digest = hashlib.sha256(json.dumps(config).encode())
    for array in [data["X"], data["y"], data["session_id"], *(split[s] for s in SPLITS)]:
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


def read_fit(path):
    try:
        with zipfile.ZipFile(path) as z:
            row = json.loads(z.read("run.json"))
            files = {item: z.read(item) for item in z.namelist() if item != "run.json"}
        return row, files
    except (OSError, EOFError, zipfile.BadZipFile, ValueError, KeyError):
        return None


def zip_item(archive, name, value):
    method = zipfile.ZIP_STORED if name.endswith(".png") else zipfile.ZIP_DEFLATED
    archive.writestr(name, value, compress_type=method, compresslevel=1 if method == zipfile.ZIP_DEFLATED else None)


def save_fit(path, row, files):
    # Publish only complete archives; interruptions cannot overwrite a valid run.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(temp_path, "w") as z:
            zip_item(z, "run.json", json.dumps(row))
            for name, value in files.items():
                zip_item(z, name, value)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def prepare_tensors(x, y, split, mean, std, device, use_timing=False):
    result = {}
    for s, idx in split.items():
        windows = x[idx]  # Advanced indexing gives a private array.
        windows -= mean
        windows /= std
        if use_timing:
            windows = timing_features(windows)
        result[s] = (torch.from_numpy(windows).to(device),
                     torch.as_tensor(y[idx], dtype=torch.long, device=device))
    return result


def train_and_report(name, seed, datasets, device, epochs, update, experiment, prefix, test_ids, truth, bf16=False):
    files = {}
    model, stats, hist = fit_one(name, seed, datasets, device, epochs, update, bf16=bf16 and not (device == "cuda" and name == "LSTM"))
    _, pred = epoch(model, make_loader(datasets["test"]))
    p, r, f, n = precision_recall_fscore_support(truth, pred, labels=[0,1,2], zero_division=0)
    row = dict(Experiment=experiment, Model=name, Seed=seed, Accuracy=(truth==pred).mean(),
                     **{"Macro precision": p.mean(), "Macro recall": r.mean(), "Macro F1": f.mean()}, **stats)
    files[f"{prefix}/per_class.csv"] = pd.DataFrame(dict(Class=CLASSES, Precision=p, Recall=r,
                                                          F1=f, Support=n)).to_csv(index=False)
    files[f"{prefix}/predictions.csv"] = pd.DataFrame(dict(window=test_ids, true=truth,
                                                           predicted=pred)).to_csv(index=False)
    files[f"{prefix}/history.csv"] = hist.to_csv(index=False)
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k,v in model.state_dict().items()}, buf)
    files[f"{prefix}/best_weights.pt"] = buf.getvalue()
    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(hist.Epoch, hist["Train loss"], label="Training")
    ax.plot(hist.Epoch, hist["Validation loss"], label="Validation")
    ax.axvline(stats["Best epoch"], color="black", ls=":", label="Best epoch")
    ax.set(title=f"{name} · seed {seed}", xlabel="Epoch", ylabel="Cross-entropy")
    ax.legend()
    files[f"{prefix}/loss.png"] = png(fig)
    cm = confusion_matrix(truth, pred, labels=[0,1,2])
    files[f"{prefix}/confusion.csv"] = pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv()
    frac = cm / cm.sum(1,keepdims=True)
    fig, ax = plt.subplots(figsize=(5,3.8), constrained_layout=True)
    ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
    short = ["Healthy", "Mechanical", "Electrical"]
    ax.set(xticks=range(3), xticklabels=short, yticks=range(3), yticklabels=short,
           xlabel="Predicted", ylabel="Actual", title=f"{name} · seed {seed}")
    for i,j in np.ndindex(3,3):
        ax.text(j,i,f"{cm[i,j]}\n{frac[i,j]:.1%}",ha="center",va="center",
                color="white" if frac[i,j]>.5 else "black")
    files[f"{prefix}/confusion.png"] = png(fig)
    if name == "Transformer":
        attention_examples(model, datasets["test"][0], truth, pred, test_ids,
                           prefix, files, device)
    return row, files


def benchmark(data, split, experiment, names, seeds, epochs, device, update, files, rows, preview=False, cache_dir=None, bf16=False):
    def put_csv(name, frame):
        files[f"{experiment}/{name}.csv"] = frame.to_csv(index=False)
    put_csv("split_audit", audit(data, split, subset=preview))
    x, y = data["X"], data["y"]
    ids = split["train"]
    train_windows = x[ids]
    mean, std = train_windows.mean((0, 1)), train_windows.std((0, 1))
    del train_windows
    std = np.where(std < 1e-8, 1., std)
    put_csv("normalization", pd.DataFrame({"Channel": CHANNELS, "Mean": mean, "Scale": std}))
    datasets = None
    fingerprint = experiment_fingerprint(data, split, experiment, epochs, device, bf16) if cache_dir else None
    membership = pd.DataFrame({k: data[k] for k in ["session_id", "rpm", "load", "y"]})
    membership["window"] = np.arange(len(y))
    for s, idx in split.items():
        membership.loc[idx, "split"] = s
    put_csv("windows", membership.dropna(subset=["split"]))
    examples = np.concatenate([ids[y[ids] == c][:2] for c in range(3)])
    files[f"{experiment}/sensor_examples.png"] = signal_figure(x[examples], y[examples], examples)
    truth = y[split["test"]]
    for seed in seeds:
        for name in names:
            prefix = f"{experiment}/{name}/seed_{seed}"
            update(name, seed, [])
            fit_path = cache_dir / f"{fingerprint}-{name}-{seed}.zip" if cache_dir else None
            # Check under the shared lock so two Streamlit sessions cannot disturb each other's RNG.
            with training_lock():
                saved = read_fit(fit_path) if fit_path else None
                if saved is None:
                    if datasets is None:
                        datasets = prepare_tensors(x, y, split, mean, std, device, use_timing=experiment == TIMING)
                    row, artifacts = train_and_report(name, seed, datasets, device, epochs, update,
                                                       experiment, prefix, split["test"], truth, bf16)
                    if fit_path:
                        try:
                            save_fit(fit_path, row, artifacts)
                        except OSError as err:
                            st.warning(f"Completed this run in memory. Could not save it for reuse: {err}")
                    row["Reused fit"] = False
                else:
                    row, artifacts = saved
                    row["Reused fit"] = True
            rows.append(row)
            files.update(artifacts)
    means, stds = summaries(rows)
    files[f"{experiment}/comparison.png"] = comparison_plot(means.loc[experiment],stds.loc[experiment])


def interpretation(rows):
    means, sd = summaries(rows)
    if TIMING in means.index.get_level_values("Experiment"):
        metrics = means.loc[TIMING]
        results = "\n".join(f"{name}: {metrics.loc[name, 'Accuracy']:.2%} test accuracy, "
                              f"macro-F1 {metrics.loc[name, 'Macro F1']:.4f}." for name in MODELS)
        return (TIMING_NOTE + "\n\n" + results +
                "\n\nThe four-by-four attention maps compare detected events. The timing scores describe "
                "a feature-engineered extension on synthetic data. The raw-sequence benchmark is a separate comparison.")
    base = means.loc["Baseline"]
    ranking = base.loc[MODELS, "Macro F1"].sort_values(ascending=False)
    rank = ", ".join(f"{m} {v:.3f}" for m,v in ranking.items())
    validation = pd.DataFrame(rows).query("Experiment == 'Baseline'").groupby("Model")["Best val loss"].mean()
    losses = ", ".join(f"{m} {validation[m]:.3f}" for m in MODELS)
    if "Transformer without PE" in base.index:
        a, b = base.loc["Transformer", "Macro F1"], base.loc["Transformer without PE", "Macro F1"]
        ablation = f"With positions: {a:.3f} macro-F1. Without positions: {b:.3f}. Difference: {a-b:+.3f}."
    else:
        ablation = "Enable experiment A to measure the effect of removing positional encoding."
    answers = [
        "1. Time series: the label depends on which source event precedes a speed event by the diagnostic lag.",
        "2. Flattening: 128 ordered steps × 4 channels become 512 fixed-position inputs.",
        "3. Position shifts: dense weights for an event at one position differ from weights at another position.",
        "4. LSTM memory: gates regulate how earlier observations are stored in, and retrieved from, the cell state.",
        "5. Embedding: a learned linear layer maps each four-sensor observation to 64 features.",
        "6. Position: the sinusoidal encoding supplies time order and information about separation between events.",
        "7. Queries specify what a time step seeks. Keys describe what other steps can match. Values supply their information.",
        "8. Long delays: each query can compare with keys at all 128 steps. Softmax weights combine their values.",
        f"9. Baseline test ranking by mean macro-F1: {rank}. Mean best validation losses: {losses}. The Evaluation view shows the train/validation curves.",
        f"10. Position ablation: {ablation} With mean pooling and no positions the encoder is permutation-invariant at evaluation.",
        "11. Attention maps quantify query-to-key weights per head. A high weight alone cannot establish causality.",
        "12. Real motors require synchronized sensors, appropriate bandwidth, speed/load coverage, class-imbalance checks and independent sessions."
    ]
    for label in ["Changed delay", "Held-out RPM"]:
        if label in means.index.get_level_values(0):
            differences = means.xs(label)["Macro F1"]
            answers.append(label + " minus baseline, macro-F1: " + ", ".join(
                f"{m} {differences[m] - base.loc[m, 'Macro F1']:+.3f}" for m in MODELS))
    return "\n\n".join(answers) + f"\n\nConclusion: Fixed-position dense, recurrent and attention models achieved {rank} on this synthetic baseline."


def companion_results(data, preferred=None):
    # Prefer a completed benchmark for this dataset when opening a new session.
    options = [(TIMING, TIMING_FILE), ("Full lab benchmark", "bldc_results.zip"),
               ("Fast preview", "bldc_preview_results.zip")]
    for mode, filename in options:
        if preferred and filename != preferred:
            continue
        path = Path(__file__).with_name(filename)
        if not path.is_file():
            continue
        blob = path.read_bytes()
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            settings = json.loads(archive.read("settings.json"))
            if settings.get("run_mode") != mode or settings.get("dataset_sha256") != data["dataset_sha256"]:
                continue
            rows = pd.read_csv(archive.open("runs.csv")).to_dict("records")
        return blob, rows, settings
    return None


@st.cache_data(max_entries=2, show_spinner="Checking speed-sensor offsets on the test windows")
def speed_offset_scores(archive, windows, targets):
    """Reuse trained timing models and perturb only the speed-channel clock."""
    with zipfile.ZipFile(io.BytesIO(archive)) as saved:
        norm = pd.read_csv(saved.open(f"{TIMING}/normalization.csv"))
        traces = (windows - norm["Mean"].to_numpy(np.float32)) / norm["Scale"].to_numpy(np.float32)
        runs = pd.read_csv(saved.open("runs.csv"))
        runs = runs[runs.Experiment == TIMING]
        features = {}
        steps = np.arange(traces.shape[1])
        for shift in (-5, -2, 0, 2, 5):
            # A positive offset delays speed readings. Hold the boundary reading at the edges.
            shifted = traces.copy()
            shifted[:, :, 3] = traces[:, np.clip(steps - shift, 0, len(steps) - 1), 3]
            features[shift] = torch.from_numpy(timing_features(shifted))
        rows = []
        with training_lock(), torch.random.fork_rng(devices=[]), torch.inference_mode():
            for run in runs.itertuples(index=False):
                prefix = f"{TIMING}/{run.Model}/seed_{run.Seed}"
                weights = torch.load(io.BytesIO(saved.read(prefix + "/best_weights.pt")),
                                     map_location="cpu", weights_only=True)
                model = model_for(run.Model, *features[0].shape[1:])
                model.load_state_dict(weights)
                model.eval()
                for shift, tensor in features.items():
                    pred = torch.cat([model(batch).argmax(1) for batch in tensor.split(128)]).numpy()
                    correct = int((pred == targets).sum())
                    rows.append({"Model": run.Model, "Seed": run.Seed,
                                 "Speed offset (ms; positive = later)": shift * 10,
                                 "Correct windows": correct, "Test windows": len(targets),
                                 "Test accuracy (%)": 100 * correct / len(targets),
                                 "Macro F1": precision_recall_fscore_support(
                                     targets, pred, average="macro", zero_division=0)[2]})
    return pd.DataFrame(rows)


def gui():
    st.set_page_config(page_title="BLDC fault diagnosis", layout="wide")
    st.title("BLDC motor fault diagnosis")
    upload = st.sidebar.file_uploader("Lab pack ZIP or dataset NPZ", type=["zip","npz"])
    if upload is None:
        path = next((Path(__file__).with_name(n) for n in [NPZ,PACK] if Path(__file__).with_name(n).exists()),None)
        if path is None:
            st.info("Upload the original lab ZIP or its bldc_synthetic_sequences.npz file.")
            return
        key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    else:
        key = upload.file_id
    saved_names = [name for name in [TIMING_FILE, "bldc_results.zip", "bldc_preview_results.zip"]
                   if Path(__file__).with_name(name).is_file()]
    preferred = st.sidebar.selectbox("Saved results", saved_names) if len(saved_names) > 1 else None
    archive_version = tuple((name, Path(__file__).with_name(name).stat().st_mtime_ns) for name in saved_names)
    key = (key, preferred, archive_version)
    state = st.session_state
    if state.get("source") != key or "dataset" not in state:
        try:
            source = upload.getvalue() if upload is not None else path.read_bytes()
            source_name = upload.name if upload is not None else path.name
            state.dataset = read_data(source, source_name.lower().endswith(".zip"))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as err:
            st.error(f"Could not validate the supplied dataset: {err}")
            return
        state.pop("results", None)
        state.source = key
        try:
            saved = companion_results(state.dataset, preferred)
            if saved is not None:
                state.results = saved
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            st.warning("The saved results ZIP could not be opened. Select Train and compare to generate it.")

    data = state.dataset
    mode = st.sidebar.radio("Run mode", ["Fast preview", "Full-data check", "Full lab benchmark", TIMING])
    preview = mode == "Fast preview"
    if preview:
        st.sidebar.caption("Three models · 2 epochs each · 480 training windows. "
                           "Preview scores are for checking the dashboard.")

    pos = delay = rpm = False
    lag, band = (10, 25), (2000, 2400)
    if mode == TIMING:
        st.sidebar.caption(TIMING_NOTE)
    if not preview and mode != TIMING:
        with st.sidebar.expander("Additional investigations"):
            pos = st.checkbox("A · Remove positional encoding", value=mode == "Full lab benchmark")
            delay = st.checkbox("B · Regenerate with a different lag")
            lag = st.slider("Alternative lag (samples)",7,90,(10,25))
            rpm = st.checkbox("C · Hold out an RPM band")
            band = st.slider("Test RPM band",900,2400,(2000,2400),step=25)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, epochs = {
        "Fast preview": ([17], 2), "Full-data check": ([17], 1),
        "Full lab benchmark": ([17, 29, 41], 60), TIMING: ([17, 29, 41], 60)
    }[mode]
    if mode in ("Full lab benchmark", TIMING):
        seeds = st.sidebar.multiselect("Benchmark seeds", [17, 29, 41], default=[17, 29, 41],
            help="For a staged run, start with 17. Select all three later to complete the benchmark "
                 "using the same splits and stopping rule.")
    n_fits = len(seeds) * (3 + int(pos) + 3 * int(delay) + 3 * int(rpm))
    st.sidebar.caption(f"{n_fits} training runs · at most {n_fits * epochs} epochs in total")
    st.sidebar.caption(f"{device.upper()} · seeds {seeds} · up to {epochs} epochs · patience 10")
    bf16 = False
    if native_bf16(device):
        bf16 = st.sidebar.checkbox("Use hardware BF16 training", value=device == "cuda" and mode != TIMING,
            help="Speed varies by processor. Uses reduced precision for eligible training operations. Weights, validation and test "
                 "stay in FP32. CUDA LSTM training also uses FP32. Turn off to use FP32 throughout.")
    reuse = st.sidebar.checkbox("Reuse completed runs", value=True,
        help="Saves each completed model and seed locally. Restarting can reuse these fits; "
             "a partially trained model restarts at epoch 1.")
    start = st.sidebar.button("Train and compare",type="primary", disabled=not seeds)
    if start:
        if delay and tuple(lag)==(28,55):
            st.error("Choose a lag range different from the baseline.")
            return
        try:
            rpm_indices = rpm_split(data,band) if rpm else None
            if rpm:
                audit(data,rpm_indices)
        except ValueError as err:
            st.error(str(err)); return
        torch.set_num_threads(min(4,torch.get_num_threads()))
        cache_dir = None
        if reuse:
            cache_dir = Path(os.environ.get("BLDC_CACHE_DIR") or Path.home() / ".bldc_lab_cache")
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError as err:
                st.warning(f"Local run cache unavailable; this benchmark will run in memory: {err}")
                cache_dir = None
        files, rows = {}, []
        settings = dict(run_mode=mode, dataset_sha256=data["dataset_sha256"], metadata=data["meta"], seeds=seeds, epochs=epochs, device=device,
                        architectures=TIMING_ARCH if mode == TIMING else ARCH, batch_size=128, optimizer="Adam", lr=.001, weight_decay=.0001,
                        patience=10, clip_norm=1., loss="cross entropy", position_ablation=pos,
                        alternative_lag=lag if delay else None, held_out_rpm=band if rpm else None)
        jobs = [(TIMING if mode == TIMING else "Baseline",data,preview_split(data) if preview else data["split"], MODELS+(["Transformer without PE"] if pos else []))]
        if delay:
            with st.spinner("Generating alternative-delay sessions"):
                other = changed_delay(data["meta"]["seed"],*lag)
            if not all(np.array_equal(other[k],data[k]) for k in ["session_id","y"]):
                st.error("Alternate generator session order differs from the supplied dataset."); return
            jobs.append(("Changed delay",other,data["split"],MODELS))
        if rpm:
            jobs.append(("Held-out RPM",data,rpm_indices,MODELS))
        status, live = st.empty(), st.empty()
        for experiment, ds, split, names in jobs:
            def update(name,seed,history):
                if not history:
                    status.write(f"Starting run {len(rows)+1}/{n_fits} · {experiment} · {name} · seed {seed}")
                    live.empty()
                    return
                e,tl,vl,acc = history[-1]
                status.write(f"Run {len(rows)+1}/{n_fits} · **{experiment} · {name} · seed {seed}** — epoch {e}, validation loss {vl:.4f}, accuracy {acc:.1%}")
                if e == 1 or e % 3 == 0:
                    h = pd.DataFrame(history,columns=["Epoch","Train","Validation","Accuracy"])
                    live.line_chart(h,x="Epoch",y=["Train","Validation"],height=200)
            benchmark(ds,split,experiment,names,seeds,epochs,device,update,files,rows,preview=preview,cache_dir=cache_dir,bf16=bf16)
        status.empty(); live.empty()
        settings["reused_fits"] = sum(row["Reused fit"] for row in rows)
        settings["training_precision"] = {
            model_name: "BF16 autocast" if bf16 and not (device == "cuda" and model_name == "LSTM")
            else "FP32" for model_name in {row["Model"] for row in rows}
        }
        settings["evaluation_precision"] = "FP32"
        files["settings.json"] = json.dumps(settings, indent=2)
        means, stds = summaries(rows)
        files["runs.csv"] = pd.DataFrame(rows).to_csv(index=False)
        files["means.csv"], files["sample_sd.csv"] = means.to_csv(), stds.to_csv()
        files["interpretation.txt"] = interpretation(rows)
        if preview:
            files["interpretation.txt"] = ("Fast preview: two epochs, one seed, 480 training windows. "
                                           "Use the full benchmark for lab conclusions.\n\n" + files["interpretation.txt"])
        archive = io.BytesIO()
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            for filename,value in files.items():
                zip_item(z,filename,value)
        state.results = (archive.getvalue(), rows, settings)

    tab = st.radio("View",["Dataset","Comparison","Evaluation","Attention","Interpretation"],horizontal=True)
    if tab == "Dataset":
        st.dataframe(audit(data,data["split"],True),hide_index=True)
        st.caption("100 Hz · 1.28 seconds · 128 steps × four synthetic monitoring features · session-disjoint splits")
        st.json(data["meta"],expanded=False)
        cls = st.selectbox("Inspect condition",CLASSES)
        ids = np.flatnonzero(data["y"]==CLASSES.index(cls))
        i = st.select_slider("Window index",options=ids.tolist())
        trace = pd.DataFrame(data["X"][i],columns=CHANNELS,index=np.arange(128)/100)
        st.line_chart(trace,x_label="Time (s)",y_label="Synthetic feature units")
        if "results" not in state:
            st.info("Select Train and compare to generate the results.")
    if "results" not in state:
        if tab != "Dataset":
            st.info("Train the models first.")
        return
    archive, rows, settings = state.results
    runs = pd.DataFrame(rows)
    shown_mode = settings.get("run_mode", "Previous run")
    if shown_mode == TIMING:
        st.info(TIMING_NOTE)
    if shown_mode == "Full lab benchmark" and len(settings["seeds"]) < 3:
        st.info(f"Staged full-data benchmark: {len(settings['seeds'])} of 3 seeds. "
                "Select all three benchmark seeds for the lab submission.")
    if shown_mode == "Fast preview":
        st.caption("Fast preview results · 480 training, 120 validation and 1,080 test windows · one seed. "
                   "Select Full lab benchmark for the submission run.")
    filename = "bldc_preview_results.zip" if shown_mode == "Fast preview" else "bldc_results.zip"
    if shown_mode == TIMING:
        filename = TIMING_FILE
    st.sidebar.download_button("Download complete results",archive,filename,"application/zip")
    st.sidebar.caption(f"Displayed run: {shown_mode}, seeds {settings['seeds']}, epoch limit {settings['epochs']}.")
    if "reused_fits" in settings:
        st.sidebar.caption(f"{settings['reused_fits']} of {len(rows)} fits reused. "
                           "Training times refer to the original fits.")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        exp = st.selectbox("Result experiment",runs.Experiment.unique())
        group = runs[runs.Experiment==exp]
        def table(path):
            return pd.read_csv(io.BytesIO(z.read(path)))
        if tab == "Dataset":
            st.dataframe(table(f"{exp}/split_audit.csv"),hide_index=True)
            st.image(z.read(f"{exp}/sensor_examples.png"))
            norm = table(f"{exp}/normalization.csv")
            st.dataframe(norm, hide_index=True)
            if exp == TIMING:
                window = data["X"][i:i + 1].copy()
                window -= norm["Mean"].to_numpy(dtype=np.float32)
                window /= norm["Scale"].to_numpy(dtype=np.float32)
                events = event_steps(window)[0]
                st.subheader(f"Detected events in window {i}")
                st.caption("A positive delay means the sensor event came before the speed event.")
                st.dataframe(pd.DataFrame({"Sensor": CHANNELS, "Event step": events,
                                           "Event time (s)": events / 100,
                                           "Delay to speed (steps)": events[3] - events}), hide_index=True)
        elif tab == "Comparison":
            st.image(z.read(f"{exp}/comparison.png"))
            st.caption("Whiskers and ± values show sample SD across initialization seeds. One seed gives no SD estimate.")
            st.dataframe(table("means.csv"),hide_index=True)
            st.dataframe(table("sample_sd.csv"),hide_index=True)
            st.dataframe(group,hide_index=True)
            if exp == TIMING and st.checkbox("Show speed-sensor timing test"):
                ids = data["split"]["test"]
                scores = speed_offset_scores(archive, data["X"][ids], data["y"][ids])
                st.caption("Mean test accuracy (%) across the displayed seeds. Negative offsets move the "
                           "speed signal earlier. Zero uses the recorded timing. Labels and weights stay fixed.")
                by_offset = scores.pivot_table(index="Speed offset (ms; positive = later)",
                                               columns="Model", values="Test accuracy (%)")
                st.dataframe(by_offset[MODELS].style.format("{:.2f}%"))
                st.download_button("Download timing test scores", scores.to_csv(index=False).encode(),
                                   "bldc_speed_offset_results.csv", "text/csv")
            st.json(settings,expanded=False)
        elif tab == "Interpretation":
            st.write(z.read("interpretation.txt").decode())
        else:
            seed = st.selectbox("Initialization seed",group.Seed.unique())
            if tab == "Evaluation":
                for name in group.Model.unique():
                    prefix = f"{exp}/{name}/seed_{seed}"
                    st.subheader(name)
                    left,right = st.columns(2)
                    left.image(z.read(prefix+"/confusion.png"))
                    right.image(z.read(prefix+"/loss.png"))
                    st.dataframe(table(prefix+"/per_class.csv"),hide_index=True)
            else:
                prefix = f"{exp}/Transformer/seed_{seed}/attention_"
                st.write(z.read(prefix+"examples.txt").decode())
                for path in z.namelist():
                    if path.startswith(prefix) and path.endswith(".png"):
                        st.image(z.read(path))


if __name__ == "__main__":
    gui()
