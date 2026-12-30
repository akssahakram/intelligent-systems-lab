# Intelligent Systems Lab

MCT-452 | Mechatronics and Control Engineering | UET Lahore

Each session links to its Python source and run instructions. Sessions 6A and 6B have separate folders.

| Session | Lab session topic | Python source | Outcome mapping |
|---|---|---|---|
| [lab01](lab01/README.md) | Path Planning with A\* and D\* Lite | [astar_dstar_dashboard.py](lab01/astar_dstar_dashboard.py) | CLO 1, PLO10, Aff3 |
| [lab02](lab02/README.md) | SLAM with Variable Field of View | [slam_sim.py](lab02/slam_sim.py) | CLO 1, PLO10, Aff3 |
| [lab03](lab03/README.md) | Robot Localization using HMM and Filtering | [hmm_robot_localization.py](lab03/hmm_robot_localization.py) | CLO 1, PLO10, Aff3 |
| [lab04](lab04/README.md) | Viterbi Path Decoding and Path Accuracy Evaluation | [hmm_viterbi_gui.py](lab04/hmm_viterbi_gui.py) | CLO 1, PLO10, Aff3 |
| [lab05](lab05/README.md) | System for Tracking Multiple Agents (HMM) | [trackingmultipleagents.py](lab05/trackingmultipleagents.py) | CLO 1, PLO10, Aff3 |
| [lab06a](lab06a/README.md) | Multiple-Agent Tracking: Particle Filter vs Kalman Filter | [multi_agent_tracker_comparison.py](lab06a/multi_agent_tracker_comparison.py) | CLO 1, PLO10, Aff3 |
| [lab06b](lab06b/README.md) | Switching Kalman Filter for Quadcopter State Estimation | [quadcopter_switching_kalman.py](lab06b/quadcopter_switching_kalman.py) | CLO 2, PLO4, Cog5 |
| [lab07](lab07/README.md) | Linear Classification for Quadcopter Flight-Mode Recognition | [quadcopter_linear_lab.py](lab07/quadcopter_linear_lab.py) | CLO 2, PLO4, Cog5 |
| [lab08](lab08/README.md) | MLP Classification for Quadcopter Flight-Mode Recognition | [mlp_playground.py](lab08/mlp_playground.py) | CLO 2, PLO4, Cog5 |
| [lab09](lab09/README.md) | Temporal Maneuver Recognition and Tracking with LSTM | [quadcopter_lab.py](lab09/quadcopter_lab.py) | CLO 2, PLO4, Cog5 |
| [lab10](lab10/README.md) | Transformers for BLDC Motor Fault Diagnosis | [bldc_accuracy.py](lab10/bldc_accuracy.py) · [bldc_lab.py](lab10/bldc_lab.py) | CLO 2, PLO4, Cog5 |
| [lab11](lab11/README.md) | Anomaly Detection in a 3-DOF Robotic Arm | [arm_lab.py](lab11/arm_lab.py) | CLO 2, PLO4, Cog5 |

## Run a lab

Choose a session above, open its folder and follow the commands in its README. Use Python 3.12 in a virtual environment. Each folder lists just the packages it needs. To install dependencies for all sessions together, run `python -m pip install -r requirements.txt` from the repository root.

Labs 1–8 generate their own examples. The desktop interfaces use Matplotlib or Tkinter. The last three labs use local course files.

| Session | Local input |
| --- | --- |
| 9 | `quadcopter_option1_sequences.csv` for classification and an optional raw flight CSV for exploration |
| 10 | The BLDC lab pack ZIP or `bldc_synthetic_sequences.npz`. The separate accuracy viewer reads `bldc_speed_offset_results.csv`. |
| 11 | The supplied `ArmLab_Offline*.html` file |

The source reports label both 6A and 6B as Session 6. The outcome mapping for 6B remains provisional.
