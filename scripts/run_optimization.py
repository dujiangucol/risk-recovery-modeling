#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from risk_recovery_modeling.allocation import lagrangian_allocate  # noqa: E402
from risk_recovery_modeling.config import load_config  # noqa: E402
from risk_recovery_modeling.evaluation import decile_lift_table, write_json  # noqa: E402
from risk_recovery_modeling.features import (  # noqa: E402
    ID_COL,
    TARGET_14D,
    clean_numeric_frame,
    feature_columns,
    parse_project_date,
)
from risk_recovery_modeling.metrics import gini_from_auc, rmse, roc_auc  # noqa: E402
from risk_recovery_modeling.paths import DEFAULT_MODEL_DIR, DEFAULT_OUTPUT_DIR  # noqa: E402
from risk_recovery_modeling.validation import validate_feature_frame  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Optimize account-level recovery call allocation.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_experiment.json"))
    parser.add_argument("--features", default=str(DEFAULT_OUTPUT_DIR / "engineered_accounts.csv"))
    parser.add_argument("--data-dir", required=True, help="Directory containing phone-work records.")
    parser.add_argument("--phone-file", default="phone_activity_raw.txt", help="Raw phone activity export filename.")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--min-calls", type=int)
    parser.add_argument("--chunksize", type=int)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    return parser.parse_args()


def count_calls_14d(
    data_dir: str | Path,
    phone_file: str,
    account_dates: pd.DataFrame,
    chunksize: int,
) -> pd.DataFrame:
    phone_path = Path(data_dir) / phone_file
    account_dates = account_dates[[ID_COL, "Placement_Date"]].dropna().copy()
    account_ids = set(account_dates[ID_COL])
    counts = pd.Series(0, index=pd.Index(account_dates[ID_COL], name=ID_COL), dtype=np.int64)

    for chunk in pd.read_csv(phone_path, sep="\t", usecols=["A_id", "RecordTime"], chunksize=chunksize):
        chunk = chunk.rename(columns={"A_id": ID_COL})
        chunk = chunk[chunk[ID_COL].isin(account_ids)]
        if chunk.empty:
            continue

        chunk["RecordTime"] = pd.to_datetime(chunk["RecordTime"], format="%d%b%Y:%H:%M:%S", errors="coerce")
        merged = chunk.merge(account_dates, on=ID_COL, how="inner")
        in_window = (
            (merged["RecordTime"] >= merged["Placement_Date"])
            & (merged["RecordTime"] <= merged["Placement_Date"] + pd.Timedelta(days=14))
        )
        counts = counts.add(merged.loc[in_window].groupby(ID_COL).size(), fill_value=0).astype(np.int64)

    return counts.rename("calls_14d").reset_index()


def train_probability(train: pd.DataFrame, features: list[str], config: dict):
    dtrain = xgb.DMatrix(train[features], label=train[TARGET_14D], feature_names=features)
    params = {**config["optimization"]["probability_params"], "seed": config["random_seed"]}
    return xgb.train(
        params,
        dtrain,
        num_boost_round=config["optimization"]["probability_rounds"],
        verbose_eval=False,
    )


def train_liquidity(train: pd.DataFrame, features: list[str], config: dict):
    payers = train[train[TARGET_14D] == 1]
    dtrain = xgb.DMatrix(payers[features], label=payers["liquidity_rate_14d"], feature_names=features)
    params = {**config["optimization"]["liquidity_params"], "seed": config["random_seed"]}
    return xgb.train(
        params,
        dtrain,
        num_boost_round=config["optimization"]["liquidity_rounds"],
        verbose_eval=False,
    )


def recovery_matrix(df: pd.DataFrame, features: list[str], prob_model, liq_model, max_calls: int) -> np.ndarray:
    matrix = np.zeros((len(df), max_calls + 1), dtype=np.float32)
    balances = df["PLC_Balance"].to_numpy()

    for calls in range(max_calls + 1):
        scored = df[features].copy()
        scored["calls_14d"] = calls
        scored["calls_14d_sq"] = calls * calls
        dmatrix = xgb.DMatrix(scored[features], feature_names=features)
        prob = prob_model.predict(dmatrix).clip(0, 1)
        liq = liq_model.predict(dmatrix).clip(0, 1)
        matrix[:, calls] = prob * liq * balances

    return matrix


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    config = load_config(args.config)
    opt_config = config["optimization"]
    budget = args.budget if args.budget is not None else opt_config["budget"]
    max_calls = args.max_calls if args.max_calls is not None else opt_config["max_calls"]
    min_calls = args.min_calls if args.min_calls is not None else opt_config["min_calls"]
    chunksize = args.chunksize if args.chunksize is not None else opt_config["chunksize"]
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features)
    data_profile = validate_feature_frame(df)
    df["Placement_Date"] = parse_project_date(df["Placement_Date"])
    calls = count_calls_14d(args.data_dir, args.phone_file, df[[ID_COL, "Placement_Date"]], chunksize)
    df = df.merge(calls, on=ID_COL, how="left")
    df["calls_14d"] = df["calls_14d"].fillna(0).astype(int)
    df["calls_14d_sq"] = df["calls_14d"] ** 2

    base_features = feature_columns(df)
    features = list(dict.fromkeys([*base_features, "calls_14d", "calls_14d_sq"]))
    df = clean_numeric_frame(df, features)

    train = df[df["calls_14d"].between(opt_config["training_min_calls"], max_calls)].copy()
    prob_model = train_probability(train, features, config)
    liq_model = train_liquidity(train, features, config)

    full = xgb.DMatrix(df[features], feature_names=features)
    prob_pred = prob_model.predict(full).clip(0, 1)
    liq_pred = liq_model.predict(full).clip(0, 1)

    matrix = recovery_matrix(df, features, prob_model, liq_model, max_calls)
    allocated = lagrangian_allocate(matrix, budget=budget, min_calls=min_calls)
    current_calls = df["calls_14d"].clip(0, max_calls).to_numpy()

    results = pd.DataFrame(
        {
            ID_COL: df[ID_COL],
            "calls_actual_14d": df["calls_14d"],
            "calls_allocated": allocated,
            "calls_unconstrained_best": matrix.argmax(axis=1),
            "prob_pay_14d_pred": prob_pred,
            "liq_rate_14d_pred": liq_pred,
            "exp_recovery_current_calls": matrix[np.arange(len(df)), current_calls],
            "exp_recovery_optimized": matrix[np.arange(len(df)), allocated],
            "actual_recovery_14d": df["repayamount_nxt_14d"],
            "PLC_Balance": df["PLC_Balance"],
        }
    )
    call_curve = pd.DataFrame(
        {
            "calls": np.arange(max_calls + 1),
            "total_expected_recovery": matrix.sum(axis=0),
            "avg_expected_recovery": matrix.mean(axis=0),
        }
    )

    results.to_csv(output_dir / "optimized_call_allocation.csv", index=False)
    call_curve.to_csv(output_dir / "call_response_curve.csv", index=False)
    decile_lift_table(df[TARGET_14D], prob_pred).to_csv(output_dir / "optimization_decile_lift.csv", index=False)
    prob_model.save_model(model_dir / "xgb_probability_calls.json")
    liq_model.save_model(model_dir / "xgb_liquidity_calls.json")

    auc = roc_auc(df[TARGET_14D], prob_pred)
    metrics = {
        "experiment_name": config["experiment_name"],
        "accounts": int(len(df)),
        "training_rows": int(len(train)),
        "feature_count": int(len(features)),
        "data_profile": data_profile,
        "budget": int(budget),
        "allocated_calls": int(results["calls_allocated"].sum()),
        "probability_auc": auc,
        "probability_gini": gini_from_auc(auc),
        "liquidity_rmse": rmse(df["liquidity_rate_14d"], liq_pred),
        "expected_recovery_current_calls": float(results["exp_recovery_current_calls"].sum()),
        "expected_recovery_optimized": float(results["exp_recovery_optimized"].sum()),
        "actual_recovery_14d": float(results["actual_recovery_14d"].sum()),
    }
    write_json(output_dir / "optimization_metrics.json", metrics)
    print("Optimization run complete")
    print(f"Accounts: {len(df):,}")
    print(f"Training rows with {opt_config['training_min_calls']}-{max_calls} actual calls: {len(train):,}")
    print(f"Allocated calls: {int(results['calls_allocated'].sum()):,} / budget {budget:,}")
    print(f"14-day probability AUC: {auc:.4f}")
    print(f"14-day probability Gini: {gini_from_auc(auc):.4f}")
    print(f"14-day liquidity RMSE: {rmse(df['liquidity_rate_14d'], liq_pred):.4f}")
    print(f"Expected recovery optimized: {results['exp_recovery_optimized'].sum():,.0f}")
    print(f"Wrote: {output_dir / 'optimized_call_allocation.csv'}")
    print(f"Wrote: {output_dir / 'optimization_metrics.json'}")


if __name__ == "__main__":
    main()
