from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TARGET_30D = "repay_nxt_30d_in_v1"
TARGET_14D = "repay_nxt_14d_in_v1"
AMOUNT_30D = "repayamount_nxt_30d"
AMOUNT_14D = "repayamount_nxt_14d"
ID_COL = "A_Id"

BASE_FEATURES = [
    "days_since_last_repayment",
    "recent_repay_within_1m",
    "Age",
    "Recent_Repayment_Amt",
    "young_adult_account",
    "is_top10_city",
    "Credit_limit",
    "account_tenure_days",
    "is_top5_region",
    "balance_20k_plus",
    "Credit_limit_at_opening",
    "large_credit_increase",
    "aging",
    "city_diff",
    "zero_or_negative_other_balance",
    "is_female",
    "is_good_ageReg",
    "is_good_ageBal",
    "low_recent_repay",
    "recent_amt_rank",
    "num_plcmnt_oth_contacts_info",
    "dbself_contacts_unusual",
    "oth_contacts_high",
]

MODEL_EXCLUDE_COLUMNS = {
    ID_COL,
    "Placement_Date",
    "A_OutDate",
    "PLC_Balance",
    TARGET_30D,
    TARGET_14D,
    AMOUNT_30D,
    AMOUNT_14D,
    "liquidity_rate",
    "liquidity_rate_14d",
    "calls_14d",
    "calls_14d_sq",
}


def parse_project_date(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%d%b%Y", errors="coerce")
    parsed_with_time = pd.to_datetime(series, format="%d%b%Y:%H:%M:%S", errors="coerce")
    parsed_iso = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    return parsed.fillna(parsed_with_time).fillna(parsed_iso)


def load_raw_accounts(data_dir: str | Path, account_file: str = "accounts_raw.txt") -> pd.DataFrame:
    path = Path(data_dir) / account_file
    df = pd.read_csv(path, sep="\t")
    for col in ["Placement_Date", "A_OutDate", "Mst_Recent_Repay_Date", "Account_opening_Date"]:
        if col in df.columns:
            df[col] = parse_project_date(df[col])
    return df


def split_train_oot(
    df: pd.DataFrame,
    train_start: str = "2018-05-01",
    train_end: str = "2018-11-30",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["Placement_Date"].between(train_start, train_end)].copy()
    oot = df[df["Placement_Date"] > train_end].copy()
    return train, oot


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["liquidity_rate"] = np.where(
        out["PLC_Balance"] > 0,
        out[AMOUNT_30D] / out["PLC_Balance"],
        0,
    ).clip(0, 1)
    out["liquidity_rate_14d"] = np.where(
        out["PLC_Balance"] > 0,
        out[AMOUNT_14D] / out["PLC_Balance"],
        0,
    ).clip(0, 1)
    out["young_adult_account"] = (out["Age"] < 25).astype(int)
    out["balance_20k_plus"] = (out["PLC_Balance"] > 20_000).astype(int)
    out["city_diff"] = (out["A_CityId"] != out["resid_city_id"]).astype(int)
    out["zero_or_negative_other_balance"] = (out["Oth_account_balances"] <= 0).astype(int)
    out["is_female"] = (out["male_ind"] == 0).astype(int)
    out["oth_contacts_high"] = (out["num_plcmnt_oth_contacts_info"] >= 3).astype(int)
    out["dbself_contacts_unusual"] = (
        (out["num_plcmnt_dbslf_contacts_info"] < 13)
        | (out["num_plcmnt_dbslf_contacts_info"] > 18)
    ).astype(int)

    opening = out["Credit_limit_at_opening"].replace(0, np.nan)
    out["credit_limit_pct_change"] = (out["Credit_limit"] - out["Credit_limit_at_opening"]) / opening
    out["large_credit_increase"] = (out["credit_limit_pct_change"] > 0.5).astype(int)

    out["days_since_last_repayment"] = (
        out["Placement_Date"] - out["Mst_Recent_Repay_Date"]
    ).dt.days.clip(lower=0)
    out["recent_repay_within_1m"] = (out["days_since_last_repayment"] <= 30).astype(int)
    out["account_tenure_days"] = (
        out["Placement_Date"] - out["Account_opening_Date"]
    ).dt.days.clip(lower=0)
    return out


def learn_training_segments(train: pd.DataFrame) -> dict[str, object]:
    city_summary = (
        train.groupby("resid_city_id")
        .agg(total_accounts=(ID_COL, "count"), payer_rate=(TARGET_30D, "mean"))
        .query("total_accounts >= 100")
        .sort_values("payer_rate", ascending=False)
    )
    region_summary = (
        train.groupby("resid_RegionID")
        .agg(total_accounts=(ID_COL, "count"), payer_rate=(TARGET_30D, "mean"))
        .query("total_accounts >= 100")
        .sort_values("payer_rate", ascending=False)
    )

    train_keys = add_interaction_keys(train)
    age_region = (
        train_keys.groupby("ageReg_key")
        .agg(n=(TARGET_30D, "size"), payer_rate=(TARGET_30D, "mean"))
        .query("n >= 200 and payer_rate >= 0.368")
    )
    age_balance = (
        train_keys.groupby("ageBal_key")
        .agg(n=(TARGET_30D, "size"), payer_rate=(TARGET_30D, "mean"))
        .query("n >= 200 and payer_rate >= 0.38")
    )

    recent_amount_quantiles = train["Recent_Repayment_Amt"].quantile([0.2, 0.4, 0.6, 0.8]).to_list()
    return {
        "top10_cities": set(city_summary.head(10).index),
        "top5_regions": set(region_summary.head(5).index),
        "good_age_region": set(age_region.index),
        "good_age_balance": set(age_balance.index),
        "recent_amount_quantiles": recent_amount_quantiles,
    }


def add_interaction_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    age_bins = [0, 25, 35, 50, 60, np.inf]
    age_labels = ["lt25", "25_35", "35_50", "50_60", "60_plus"]
    aging_bins = [0, 2.0, 2.5, 3, 5, np.inf]
    aging_labels = ["le2", "2_2_5", "2_5_3", "3_5", "gt5"]
    balance_bins = [0, 7_000, 12_000, 20_000, np.inf]
    balance_labels = ["le7k", "7_12k", "12_20k", "20k_plus"]

    out["age_bucket"] = pd.cut(out["Age"], bins=age_bins, labels=age_labels, include_lowest=True)
    out["aging_bucket"] = pd.cut(out["aging"], bins=aging_bins, labels=aging_labels, include_lowest=True)
    out["balance_bucket"] = pd.cut(
        out["PLC_Balance"],
        bins=balance_bins,
        labels=balance_labels,
        include_lowest=True,
    )
    region = out["resid_RegionID"].fillna(-1).astype(int).astype(str)
    out["ageReg_key"] = out["aging_bucket"].astype(str) + "_" + region
    out["ageBal_key"] = out["age_bucket"].astype(str) + "_" + out["balance_bucket"].astype(str)
    return out


def apply_training_segments(df: pd.DataFrame, segments: dict[str, object]) -> pd.DataFrame:
    out = add_interaction_keys(df)
    out["is_top10_city"] = out["resid_city_id"].isin(segments["top10_cities"]).astype(int)
    out["is_top5_region"] = out["resid_RegionID"].isin(segments["top5_regions"]).astype(int)
    out["is_good_ageReg"] = out["ageReg_key"].isin(segments["good_age_region"]).astype(int)
    out["is_good_ageBal"] = out["ageBal_key"].isin(segments["good_age_balance"]).astype(int)

    bins = [-np.inf, *segments["recent_amount_quantiles"], np.inf]
    rank = pd.cut(out["Recent_Repayment_Amt"], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
    out["recent_amt_rank"] = rank.astype(float).fillna(1).astype(int)
    out["low_recent_repay"] = (out["recent_amt_rank"] == 1).astype(int)
    return out


def build_feature_frame(
    data_dir: str | Path,
    split: str = "oot",
    account_file: str = "accounts_raw.txt",
) -> pd.DataFrame:
    raw = load_raw_accounts(data_dir, account_file=account_file)
    train_raw, oot_raw = split_train_oot(raw)
    train = add_basic_features(train_raw)
    oot = add_basic_features(oot_raw)
    segments = learn_training_segments(train)

    selected = train if split == "train" else oot
    featured = apply_training_segments(selected, segments)

    keep_cols = [
        ID_COL,
        "Placement_Date",
        "A_OutDate",
        "PLC_Balance",
        AMOUNT_14D,
        AMOUNT_30D,
        TARGET_14D,
        TARGET_30D,
        "liquidity_rate",
        "liquidity_rate_14d",
        *BASE_FEATURES,
    ]
    keep_cols = [col for col in dict.fromkeys(keep_cols) if col in featured.columns]
    return featured[keep_cols].copy()


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.columns
        if col not in MODEL_EXCLUDE_COLUMNS and pd.api.types.is_numeric_dtype(df[col])
    ]


def clean_numeric_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    out[feature_cols] = out[feature_cols].fillna(out[feature_cols].median(numeric_only=True))
    return out
