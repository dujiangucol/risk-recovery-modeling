#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from risk_recovery_modeling.config import load_config  # noqa: E402
from risk_recovery_modeling.evaluation import (  # noqa: E402
    calibration_table,
    decile_lift_table,
    write_json,
    xgb_contribution_importance,
)
from risk_recovery_modeling.features import TARGET_30D, clean_numeric_frame, feature_columns  # noqa: E402
from risk_recovery_modeling.metrics import brier_score, gini_from_auc, log_loss, rmse, roc_auc  # noqa: E402
from risk_recovery_modeling.paths import DEFAULT_MODEL_DIR, DEFAULT_OUTPUT_DIR  # noqa: E402
from risk_recovery_modeling.validation import validate_feature_frame  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Run XGBoost champion/challenger modeling experiments.")
    parser.add_argument("--features", default=str(DEFAULT_OUTPUT_DIR / "engineered_accounts.csv"))
    parser.add_argument("--base-config", default=str(PROJECT_ROOT / "configs" / "default_experiment.json"))
    parser.add_argument("--experiment-config", default=str(PROJECT_ROOT / "configs" / "champion_challenger.json"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    return parser.parse_args()


def split_frame(df: pd.DataFrame, valid_frac: float, seed: int):
    valid = df.groupby(TARGET_30D, group_keys=False).sample(frac=valid_frac, random_state=seed)
    train = df.drop(index=valid.index)
    return train.copy(), valid.copy()


def train_candidate(train, valid, features, target, candidate, seed):
    dtrain = xgb.DMatrix(train[features], label=train[target], feature_names=features)
    dvalid = xgb.DMatrix(valid[features], label=valid[target], feature_names=features)
    params = {**candidate["params"], "seed": seed}
    return xgb.train(
        params,
        dtrain,
        num_boost_round=candidate["rounds"],
        evals=[(dvalid, "valid")],
        verbose_eval=False,
    )


def evaluate_probability(model, valid, features):
    matrix = xgb.DMatrix(valid[features], feature_names=features)
    pred = model.predict(matrix).clip(0, 1)
    auc = roc_auc(valid[TARGET_30D], pred)
    return {
        "prediction": pred,
        "auc": auc,
        "gini": gini_from_auc(auc),
        "brier": brier_score(valid[TARGET_30D], pred),
        "log_loss": log_loss(valid[TARGET_30D], pred),
    }


def evaluate_liquidity(model, valid, features):
    matrix = xgb.DMatrix(valid[features], feature_names=features)
    pred = model.predict(matrix).clip(0, 1)
    return {"prediction": pred, "rmse": rmse(valid["liquidity_rate"], pred)}


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_config(args.base_config)
    with Path(args.experiment_config).open() as handle:
        experiment_config = json.load(handle)

    df = pd.read_csv(args.features)
    data_profile = validate_feature_frame(df)
    features = feature_columns(df)
    df = clean_numeric_frame(df, features)
    train, valid = split_frame(
        df,
        valid_frac=base_config["train"]["validation_fraction"],
        seed=base_config["random_seed"],
    )

    probability_rows = []
    probability_models = {}
    for candidate in experiment_config["probability_candidates"]:
        model = train_candidate(train, valid, features, TARGET_30D, candidate, base_config["random_seed"])
        metrics = evaluate_probability(model, valid, features)
        probability_models[candidate["name"]] = (model, metrics)
        probability_rows.append(
            {
                "model_name": candidate["name"],
                "rounds": candidate["rounds"],
                "auc": metrics["auc"],
                "gini": metrics["gini"],
                "brier": metrics["brier"],
                "log_loss": metrics["log_loss"],
            }
        )

    payer_train = train[train[TARGET_30D] == 1].copy()
    liquidity_rows = []
    liquidity_models = {}
    for candidate in experiment_config["liquidity_candidates"]:
        model = train_candidate(payer_train, valid, features, "liquidity_rate", candidate, base_config["random_seed"])
        metrics = evaluate_liquidity(model, valid, features)
        liquidity_models[candidate["name"]] = (model, metrics)
        liquidity_rows.append(
            {
                "model_name": candidate["name"],
                "rounds": candidate["rounds"],
                "rmse": metrics["rmse"],
            }
        )

    probability_leaderboard = pd.DataFrame(probability_rows).sort_values(["auc", "brier"], ascending=[False, True])
    liquidity_leaderboard = pd.DataFrame(liquidity_rows).sort_values("rmse")
    best_probability_name = probability_leaderboard.iloc[0]["model_name"]
    best_liquidity_name = liquidity_leaderboard.iloc[0]["model_name"]
    best_probability_model, best_probability_metrics = probability_models[best_probability_name]
    best_liquidity_model, best_liquidity_metrics = liquidity_models[best_liquidity_name]

    valid_matrix = xgb.DMatrix(valid[features], feature_names=features)
    best_probability_pred = best_probability_metrics["prediction"]
    best_liquidity_pred = best_liquidity_metrics["prediction"]
    scored = valid[["A_Id", TARGET_30D, "liquidity_rate", "PLC_Balance"]].copy()
    scored["prob_pay_pred"] = best_probability_pred
    scored["liquidity_rate_pred"] = best_liquidity_pred
    scored["exp_recovery_pred"] = scored["prob_pay_pred"] * scored["liquidity_rate_pred"] * scored["PLC_Balance"]

    probability_leaderboard.to_csv(output_dir / "champion_probability_leaderboard.csv", index=False)
    liquidity_leaderboard.to_csv(output_dir / "champion_liquidity_leaderboard.csv", index=False)
    scored.to_csv(output_dir / "champion_validation_scores.csv", index=False)
    calibration_table(valid[TARGET_30D], best_probability_pred).to_csv(
        output_dir / "champion_calibration.csv",
        index=False,
    )
    decile_lift_table(valid[TARGET_30D], best_probability_pred).to_csv(
        output_dir / "champion_decile_lift.csv",
        index=False,
    )
    xgb_contribution_importance(best_probability_model, valid_matrix, features).to_csv(
        output_dir / "champion_probability_contributions.csv",
        index=False,
    )

    best_probability_model.save_model(model_dir / "champion_probability.json")
    best_liquidity_model.save_model(model_dir / "champion_liquidity.json")
    write_json(
        output_dir / "champion_metrics.json",
        {
            "experiment_name": experiment_config["experiment_name"],
            "data_profile": data_profile,
            "rows_train": int(len(train)),
            "rows_valid": int(len(valid)),
            "feature_count": int(len(features)),
            "best_probability_model": str(best_probability_name),
            "best_liquidity_model": str(best_liquidity_name),
            "probability": {
                "auc": best_probability_metrics["auc"],
                "gini": best_probability_metrics["gini"],
                "brier": best_probability_metrics["brier"],
                "log_loss": best_probability_metrics["log_loss"],
            },
            "liquidity": {"rmse": best_liquidity_metrics["rmse"]},
        },
    )

    print("Champion/challenger run complete")
    print(f"Best probability model: {best_probability_name}")
    print(f"Best probability AUC: {best_probability_metrics['auc']:.4f}")
    print(f"Best probability Brier: {best_probability_metrics['brier']:.4f}")
    print(f"Best liquidity model: {best_liquidity_name}")
    print(f"Best liquidity RMSE: {best_liquidity_metrics['rmse']:.4f}")
    print(f"Wrote: {output_dir / 'champion_metrics.json'}")


if __name__ == "__main__":
    main()

