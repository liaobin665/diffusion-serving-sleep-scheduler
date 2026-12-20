# diffusion-serving-sleep-scheduler

Simulator, analysis scripts, data, and figures for energy-aware sleep scheduling in diffusion-model inference serving.

## Layout

- `esim/` — event-driven simulator, scheduling and supply policies, power/queueing models, experiments
- `config/` — default configuration
- `scripts/` — model training, scenario metrics, figure generation
- `data/raw/` — anonymized input traces
- `data/derived/` — derived results used by the figures
- `models/` — energy lookup table
- `figures/` — generated figures (400 dpi)
- `docs/` — extended experimental notes and data inventory
- `tests/` — unit tests

## Setup

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python -m pytest
python scripts/make_figures.py
python scripts/train_energy_model.py
python scripts/compute_scenarios.py

python -m esim.experiments.main_experiment
python -m esim.experiments.ablation
python -m esim.experiments.compare
```

## Data

`data/raw/` contains anonymized production traces from the GenTD26 dataset.
