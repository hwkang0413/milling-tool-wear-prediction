# Milling Tool Wear Prediction

> A research framework that tests whether modeling the order of machining runs improves tool wear prediction.

| | |
|---|---|
| **Type** | Research project |
| **Period** | May 2026 – Jul 2026 |
| **Stack** | Python 3.12, PyTorch, scikit-learn, XGBoost, pandas |

## Overview

Flank wear (VB) on a milling tool grows from one run to the next, yet many models predict it from each run in isolation. This project compares two approaches under the same protocol:

- **Run-sequence models** (RNN, LSTM, GRU, TCN), which use the features of earlier runs
- **Run-independent models** (Ridge, Random Forest, SVR, XGBoost), which treat every run separately

The main hypothesis is that run-sequence models reach a lower RMSE in leave-one-case-out validation (LOCV), where each test tool is unseen during training.

## Key Features

- **Two public datasets**: NASA Ames Milling and PHM2010.
- **One protocol for every model**: shared features, folds, seeds, and metrics.
- **Relative features**: each run is described by its change from the first run of the same tool, plus cutting conditions.
- **Tracked experiments**: `experiments/ledger.yaml` records each experiment and its status, and leaderboards are generated from it.

| Dataset | Target | Cases | Features |
|---|---|---|---|
| NASA Ames Milling | VB (mm) | 15 (case 6 excluded) | Change in RMS, standard deviation, and absolute maximum, plus cutting conditions |
| PHM2010 | Maximum VB of three flutes (µm) | 3 (cases 1, 4, 6) | 70 statistics (7 sensors × 10) |

## Results

NASA Ames, 15-fold LOCV, official baseline protocol (experiment B1_S12):

| Model | Type | RMSE (mm) |
|---|---|---|
| **LSTM on run features** | Run-sequence | **0.0930** |
| Carry-forward (previous measured VB) | Reference | 0.0964 |
| GRU on run features | Run-sequence | 0.0966 |
| WDCNN on raw signals | Learned representation | 0.1086 |
| TCN on run features | Run-sequence | 0.1087 |

Shuffling the run order (experiment B4_S3) raised the RMSE of the LSTM by 63.3%, the GRU by 66.6%, and the TCN by 19.7%, which indicates that these models do use the order of runs.

The [leaderboards](./leaderboards/README.md) also list ensembles with a lower RMSE. The research notes flag several of them for an audit of possible use of future information, so they are not quoted here.

## Architecture

```
raw signals ── features per run ── change from first run ──┬── run-sequence models ────┬── LOCV ── leaderboard
                                                           └── run-independent models ─┘
```

Methods and decisions are documented in [docs/ICTC2026_methods_and_results.md](./docs/ICTC2026_methods_and_results.md) (Korean), and notation in [docs/notation.md](./docs/notation.md).

## Repository Structure

```
milling-tool-wear-prediction/
├── configs/                        # Protocol, model, and technique settings
├── datasets/                       # NASA and PHM2010 metadata and features
├── docs/                           # Research notes
├── experiments/                    # Ledger, registry, and analysis outputs
├── leaderboards/                   # Generated result tables
├── milling_experiment_framework/   # Reusable package (shared/ holds the code common to the scripts)
├── scripts/                        # Entry points (run_*, analyze_*, plot_*)
├── tests/
├── requirements.txt
└── requirements-dev.txt            # Tests and packages of single scripts
```

## Getting Started

### Prerequisites

- Python 3.12
- A GPU is optional. PyTorch falls back to the CPU.

### Installation

```bash
git clone https://github.com/hwkang0413/milling-tool-wear-prediction.git
cd milling-tool-wear-prediction
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a specific CUDA build, install PyTorch first by following the [official guide](https://pytorch.org/get-started/locally/).

| Data | Included | Needed for |
|---|---|---|
| `datasets/phm2010/feature_vector.csv`, `process_info.csv` | Yes | PHM2010 feature experiments |
| `datasets/nasa/process_info.csv`, `cutting_segment_index.csv` | Yes | NASA experiments |
| `datasets/nasa/raw_signal.csv` (about 119 MB) | No | NASA experiments |
| `datasets/phm2010/raw_signal.csv` (about 11 GB) | No | PHM2010 raw-signal models |

### Usage

Run all commands from the repository root. Results are written to `experiments/executions/`, which Git ignores.

```bash
# PHM2010 baseline with nine models (no raw signals needed)
python scripts/run_B1_S1_phm2010_feature_baseline.py

# PHM2010 with raw, relative, and combined features
python scripts/run_E5_S1_phm2010_delta_feature.py

# PHM2010 with per-flute label augmentation
python scripts/run_B1_S2_phm2010_flute_augment.py
```

On Windows, set `PYTHONUTF8=1` if you redirect the output of a script to a file.

Many NASA scripts have a `--smoke` option that runs a short version first.

To run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

## Limitations

- Two test files are skipped because they test scripts that are no longer in the repository.
- Of the 15 NASA cases, 14 share their cutting conditions with another case, so the results measure generalization to new tools rather than to new conditions.
- Each script records one experiment with its own settings, so similar training loops still appear in many scripts.
- Some analysis and ensemble scripts read the results of an earlier experiment from `experiments/executions/`, which is not included. Run that experiment first.

## Team

Hyunwoo Kang

## License and Acknowledgements

Released under the MIT License. See [LICENSE](./LICENSE).

The data come from the NASA Ames milling dataset and the PHM Society 2010 data challenge.
