from pathlib import Path

import pandas as pd
import streamlit as st

st.title("BLDC motor fault diagnosis")
st.caption("Test accuracy under simulated speed-sensor timing offsets")

source = Path(__file__).with_name("bldc_speed_offset_results.csv")
if not source.is_file():
    source = st.file_uploader("Upload bldc_speed_offset_results.csv", type="csv")
    if source is None:
        st.stop()

runs = pd.read_csv(source)
offset_col = "Speed offset (ms; positive = later)"
offsets = sorted(runs[offset_col].unique())
offset = st.selectbox("Speed-sensor offset (ms)", offsets, index=offsets.index(-20),
                      help="Negative means early. Zero means synchronized. Positive means late.")

selected = runs.loc[runs[offset_col] == offset].copy()
selected["Accuracy"] = 100 * selected["Correct windows"] / selected["Test windows"]
means = selected.groupby("Model")["Accuracy"].mean()

for column, (model, accuracy) in zip(st.columns(len(means)), means.items()):
    column.metric(model, f"{accuracy:.2f}%")

st.caption(f"Mean across {selected['Seed'].nunique()} seeds on the same held-out windows.")
