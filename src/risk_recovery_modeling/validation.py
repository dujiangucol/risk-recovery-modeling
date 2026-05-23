from __future__ import annotations

import pandas as pd


RAW_ACCOUNT_REQUIRED_COLUMNS = {
    "A_Id",
    "Placement_Date",
    "PLC_Balance",
    "repay_nxt_14d_in_v1",
    "repay_nxt_30d_in_v1",
    "repayamount_nxt_14d",
    "repayamount_nxt_30d",
    "Age",
    "Credit_limit",
    "Credit_limit_at_opening",
}

FEATURE_REQUIRED_COLUMNS = {
    "A_Id",
    "Placement_Date",
    "PLC_Balance",
    "repay_nxt_14d_in_v1",
    "repay_nxt_30d_in_v1",
    "repayamount_nxt_14d",
    "liquidity_rate",
    "liquidity_rate_14d",
}


def require_columns(df: pd.DataFrame, required: set[str], frame_name: str) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {missing}")


def validate_feature_frame(df: pd.DataFrame) -> dict[str, int | float]:
    require_columns(df, FEATURE_REQUIRED_COLUMNS, "feature frame")
    if df.empty:
        raise ValueError("feature frame is empty.")
    if df["A_Id"].duplicated().any():
        raise ValueError("feature frame contains duplicate A_Id values.")
    if (df["PLC_Balance"] < 0).any():
        raise ValueError("feature frame contains negative PLC_Balance values.")

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "payer_rate_14d": float(df["repay_nxt_14d_in_v1"].mean()),
        "payer_rate_30d": float(df["repay_nxt_30d_in_v1"].mean()),
        "avg_balance": float(df["PLC_Balance"].mean()),
    }

