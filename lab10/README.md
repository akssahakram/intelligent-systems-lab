# Lab 10 — Transformers for BLDC Motor Fault Diagnosis

[bldc_lab.py](bldc_lab.py) · [bldc_accuracy.py](bldc_accuracy.py)

This lab compares MLP, LSTM and Transformer approaches for time-dependent BLDC motor fault classification. The additional viewer examines timing-offset results.

## Run

Start in the `lab10` folder with Python 3.12.

```bash
python -m pip install numpy pandas matplotlib scipy scikit-learn torch streamlit
python -m streamlit run bldc_lab.py
```

Upload `BLDC_Transformer_Fault_Diagnosis_Lab_Pack.zip` or `bldc_synthetic_sequences.npz` in the sidebar, or put it beside the script. Choose **Fast preview** for a two-epoch check. Choose **Event timing** for the timing experiment.

To inspect saved speed-offset results, run `python -m streamlit run bldc_accuracy.py` and open `bldc_speed_offset_results.csv`.
