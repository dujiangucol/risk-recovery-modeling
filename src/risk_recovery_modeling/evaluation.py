from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def decile_lift_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y_true": y_true, "score": y_score}).sort_values("score", ascending=False)
    frame["decile"] = pd.qcut(np.arange(len(frame)), q=n_bins, labels=False) + 1
    overall_rate = frame["y_true"].mean()
    lift = (
        frame.groupby("decile", as_index=False)
        .agg(accounts=("y_true", "size"), avg_score=("score", "mean"), actual_rate=("y_true", "mean"))
        .sort_values("decile")
    )
    lift["lift_vs_average"] = lift["actual_rate"] / overall_rate if overall_rate else np.nan
    return lift


def calibration_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y_true": y_true, "score": y_score}).copy()
    frame["score_bin"] = pd.qcut(frame["score"], q=n_bins, labels=False, duplicates="drop") + 1
    return (
        frame.groupby("score_bin", as_index=False)
        .agg(
            accounts=("y_true", "size"),
            avg_predicted_probability=("score", "mean"),
            actual_payment_rate=("y_true", "mean"),
        )
        .sort_values("score_bin")
    )


def xgb_contribution_importance(model, matrix, feature_names: list[str]) -> pd.DataFrame:
    contributions = model.predict(matrix, pred_contribs=True)
    mean_abs = np.abs(contributions[:, :-1]).mean(axis=0)
    importance = pd.DataFrame({"feature": feature_names, "mean_abs_contribution": mean_abs})
    total = importance["mean_abs_contribution"].sum()
    importance["share"] = importance["mean_abs_contribution"] / total if total else 0
    return importance.sort_values("mean_abs_contribution", ascending=False).reset_index(drop=True)


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
