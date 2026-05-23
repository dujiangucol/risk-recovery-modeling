#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from risk_recovery_modeling.config import load_config  # noqa: E402
from risk_recovery_modeling.evaluation import decile_lift_table, write_json  # noqa: E402
from risk_recovery_modeling.features import (  # noqa: E402
    ID_COL,
    TARGET_30D,
    clean_numeric_frame,
    feature_columns,
)
from risk_recovery_modeling.metrics import gini_from_auc, rmse, roc_auc  # noqa: E402
from risk_recovery_modeling.paths import DEFAULT_MODEL_DIR, DEFAULT_OUTPUT_DIR  # noqa: E402
from risk_recovery_modeling.validation import validate_feature_frame  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline risk-recovery models.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_experiment.json"))
    parser.add_argument("--features", default=str(DEFAULT_OUTPUT_DIR / "engineered_accounts.csv"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    return parser.parse_args()


def split_frame(df: pd.DataFrame, valid_frac: float = 0.25, seed: int = 42):
    valid = df.groupby(TARGET_30D, group_keys=False).sample(frac=valid_frac, random_state=seed)
    train = df.drop(index=valid.index)
    return train.copy(), valid.copy()


def train_probability(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], config: dict):
    dtrain = xgb.DMatrix(train[features], label=train[TARGET_30D], feature_names=features)
    dvalid = xgb.DMatrix(valid[features], label=valid[TARGET_30D], feature_names=features)
    params = {**config["train"]["probability_params"], "seed": config["random_seed"]}
    return xgb.train(
        params,
        dtrain,
        num_boost_round=config["train"]["probability_rounds"],
        evals=[(dvalid, "valid")],
        verbose_eval=False,
    )


def train_liquidity(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], config: dict):
    payers = train[train[TARGET_30D] == 1]
    dtrain = xgb.DMatrix(payers[features], label=payers["liquidity_rate"], feature_names=features)
    dvalid = xgb.DMatrix(valid[features], label=valid["liquidity_rate"], feature_names=features)
    params = {**config["train"]["liquidity_params"], "seed": config["random_seed"]}
    return xgb.train(
        params,
        dtrain,
        num_boost_round=config["train"]["liquidity_rounds"],
        evals=[(dvalid, "valid")],
        verbose_eval=False,
    )


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    config = load_config(args.config)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features)
    data_profile = validate_feature_frame(df)
    features = feature_columns(df)
    df = clean_numeric_frame(df, features)
    train, valid = split_frame(
        df,
        valid_frac=config["train"]["validation_fraction"],
        seed=config["random_seed"],
    )

    prob_model = train_probability(train, valid, features, config)
    liq_model = train_liquidity(train, valid, features, config)

    dvalid = xgb.DMatrix(valid[features], feature_names=features)
    prob_pred = prob_model.predict(dvalid).clip(0, 1)
    liq_pred = liq_model.predict(dvalid).clip(0, 1)
    auc = roc_auc(valid[TARGET_30D], prob_pred)

    scores = valid[[ID_COL, TARGET_30D, "liquidity_rate", "PLC_Balance"]].copy()
    scores["prob_pay_pred"] = prob_pred
    scores["liquidity_rate_pred"] = liq_pred
    scores["exp_recovery_pred"] = scores["prob_pay_pred"] * scores["liquidity_rate_pred"] * scores["PLC_Balance"]
    scores.to_csv(output_dir / "baseline_validation_scores.csv", index=False)
    decile_lift_table(valid[TARGET_30D], prob_pred).to_csv(output_dir / "baseline_decile_lift.csv", index=False)
    pd.Series(features, name="feature").to_csv(output_dir / "baseline_features.csv", index=False)
    prob_model.save_model(model_dir / "xgb_probability.json")
    liq_model.save_model(model_dir / "xgb_liquidity.json")
    metrics = {
        "experiment_name": config["experiment_name"],
        "rows_train": int(len(train)),
        "rows_valid": int(len(valid)),
        "feature_count": int(len(features)),
        "data_profile": data_profile,
        "probability_auc": auc,
        "probability_gini": gini_from_auc(auc),
        "liquidity_rmse": rmse(valid["liquidity_rate"], liq_pred),
    }
    write_json(output_dir / "baseline_metrics.json", metrics)

    print("Baseline run complete")
    print(f"Rows: train={len(train):,}, valid={len(valid):,}")
    print(f"Features: {len(features)}")
    print(f"Probability AUC: {auc:.4f}")
    print(f"Probability Gini: {gini_from_auc(auc):.4f}")
    print(f"Liquidity RMSE: {rmse(valid['liquidity_rate'], liq_pred):.4f}")
    print(f"Wrote: {output_dir / 'baseline_validation_scores.csv'}")
    print(f"Wrote: {output_dir / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
