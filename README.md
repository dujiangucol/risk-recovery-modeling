# Risk Recovery Modeling

This project demonstrates a recovery-risk modeling workflow for prioritizing collection effort under a limited call-capacity budget.

The pipeline:

1. Builds account-level recovery features from raw operational tables.
2. Trains payer-probability and liquidation-rate models.
3. Estimates expected recovery by account.
4. Simulates recovery response across possible call counts.
5. Allocates calls under a fixed budget using a fast constrained optimizer.

No raw data is included in this repository.

## Machine Learning Engineering Features

- Config-driven experiments in `configs/default_experiment.json`
- One-command orchestration through `scripts/run_pipeline.py`
- Dataset validation before modeling
- JSON metrics artifacts for baseline and optimization runs
- Decile lift tables for probability-model diagnostics
- Champion/challenger model comparison for stronger experiment discipline
- Calibration diagnostics for probability quality
- XGBoost contribution importance for explainability
- Explicit model, output, and report artifact boundaries
- Privacy-safe defaults for raw input filenames

## Repository Layout

```text
src/risk_recovery_modeling/
  allocation.py      # constrained call-budget allocation
  features.py        # raw data parsing and feature engineering
  metrics.py         # lightweight model metrics
  paths.py           # default output/model paths

scripts/
  build_features.py      # raw files -> engineered feature table
  run_baseline.py        # baseline payer/liquidity models
  run_champion_challenger.py
  run_optimization.py    # call-response modeling and budget allocation
  run_pipeline.py        # one-command end-to-end orchestration
  make_report.py         # concise Markdown result summary

configs/
  default_experiment.json
  champion_challenger.json
```

## Data Contract

Place private data outside git, then pass its folder with `--data-dir`.

Expected raw files, with configurable names:

- Account-level placement and repayment export
- Phone activity export

The `.gitignore` blocks raw data, notebooks, decks, generated outputs, and model artifacts.

## Quick Start

```bash
python3 -m pip install -r requirements.txt

python3 scripts/run_pipeline.py \
  --data-dir "/path/to/private/data" \
  --account-file "accounts_raw.txt" \
  --phone-file "phone_activity_raw.txt" \
  --run-champion
```

Or run stages individually:

```bash
python3 -m pip install -r requirements.txt

python3 scripts/build_features.py \
  --data-dir "/path/to/private/data" \
  --account-file "accounts_raw.txt"

python3 scripts/run_baseline.py

python3 scripts/run_champion_challenger.py

python3 scripts/run_optimization.py \
  --data-dir "/path/to/private/data" \
  --phone-file "phone_activity_raw.txt"

python3 scripts/make_report.py
```

Generated files are written under `outputs/` and `models/`, both ignored by git.

Key generated artifacts:

- `outputs/baseline_metrics.json`
- `outputs/baseline_decile_lift.csv`
- `outputs/optimization_metrics.json`
- `outputs/optimization_decile_lift.csv`
- `outputs/champion_probability_leaderboard.csv`
- `outputs/champion_liquidity_leaderboard.csv`
- `outputs/champion_calibration.csv`
- `outputs/champion_probability_contributions.csv`
- `outputs/optimized_call_allocation.csv`
- `outputs/summary_report.md`

## Modeling Approach

The baseline model separates recovery into two components:

- Probability of payment
- Conditional liquidation rate

Expected recovery is estimated as:

```text
probability_of_payment * liquidation_rate * balance
```

The optimization stage retrains call-sensitive 14-day models with observed call counts, scores each account for 0 to 30 possible calls, and allocates a fixed call budget to maximize expected recovery.

## Portfolio Note

This repository intentionally contains only generalized code and project structure. Private data, company materials, presentations, notebooks, and generated model artifacts are excluded.
