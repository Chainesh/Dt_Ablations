# Experiments with Decision Transformer Datasets

This repo builds MuJoCo offline RL datasets and then uses them for Jupyter-based Decision Transformer experiments.

## Quickstart (uv)
- Install [uv](https://github.com/astral-sh/uv) and ensure you have MuJoCo dependencies available for Gymnasium.
- Create and activate an environment:
  ```bash
  uv venv .venv
  source .venv/bin/activate
  ```
- Install runtime dependencies:
  ```bash
  uv pip install "gymnasium[mujoco]" mujoco stable-baselines3[extra] numpy matplotlib seaborn jupyter
  ```

## Dataset tooling (Dataset/)
- `Dataset/mujoco_dataset.py`: trains PPO medium/expert policies until return thresholds are met, collects random/medium/expert trajectories (3000/2000/2000 by default), and saves a timestamped pickle plus the trained policies in `datasets/`.
- `Dataset/collect_policy_data.py`: loads a saved PPO policy and rolls out additional trajectories to a new pickle; edit the variables in `__main__` or import `extract_trajectories_from_policy(...)`.
- `Dataset/visualize_dataset.py`: loads a dataset pickle, prints basic stats, and saves histogram/violin plots of returns and episode lengths (`*_visualization.png`).

## Generate a dataset
- Run the default sweep (HalfCheetah-v5 and Hopper-v5 thresholds defined in `__main__`):
  ```bash
  python Dataset/mujoco_dataset.py
  ```
- To build a single dataset programmatically:
  ```bash
  python - <<'PY'
  from Dataset.mujoco_dataset import create_dataset
  create_dataset("HalfCheetah-v5", medium_threshold=2000, expert_threshold=3700)
  PY
  ```
- Outputs: `datasets/<env>_dt_<timestamp>.pkl` plus `*_medium_policy_*.zip` and `*_expert_policy_*.zip`.

## Visualize and inspect
- Point the helper at a generated pickle (set `dataset_path` inside the script or pass via `python -c`):
  ```bash
  python - <<'PY'
  from Dataset.visualize_dataset import print_detailed_stats, visualize_dataset
  dataset_path = "datasets/halfcheetah_dt_<timestamp>.pkl"
  print_detailed_stats(dataset_path)
  visualize_dataset(dataset_path)
  PY
  ```
- The script writes `*_visualization.png` alongside the pickle and opens a matplotlib window.

## Jupyter experiments
- Activate the env, then launch the notebook that consumes the generated dataset:
  ```bash
  source .venv/bin/activate
  jupyter lab Jupyter/ablations_dt.ipynb   # or: jupyter notebook …
  ```
- Update the notebook cells to point at the pickle produced in `datasets/` before running ablations.
