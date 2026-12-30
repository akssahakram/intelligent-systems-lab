# Lab 09 — Temporal Maneuver Recognition and Tracking with LSTM

[quadcopter_lab.py](quadcopter_lab.py)

This lab recognizes temporal flight maneuvers using LSTM and other sequence classifiers.

## Run

Start in the `lab09` folder with Python 3.12.

```bash
python -m pip install numpy pandas matplotlib scikit-learn torch streamlit altair
python -m streamlit run quadcopter_lab.py
```

Place `quadcopter_option1_sequences.csv` beside the script or upload it in the dashboard. For the raw flight explorer, use `quadcopter_option1_raw_flights.csv`.

To train from the terminal, run `python quadcopter_lab.py --sequences quadcopter_option1_sequences.csv --output lab_results`.
