#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from risk_recovery_modeling.features import build_feature_frame  # noqa: E402
from risk_recovery_modeling.paths import DEFAULT_OUTPUT_DIR  # noqa: E402
from risk_recovery_modeling.validation import validate_feature_frame  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Build engineered recovery-modeling features.")
    parser.add_argument("--data-dir", required=True, help="Directory containing raw account files.")
    parser.add_argument("--account-file", default="accounts_raw.txt", help="Raw account export filename.")
    parser.add_argument("--split", choices=["train", "oot"], default="oot")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR / "engineered_accounts.csv"))
    return parser.parse_args()


def main():
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = build_feature_frame(args.data_dir, split=args.split, account_file=args.account_file)
    profile = validate_feature_frame(df)
    df.to_csv(output, index=False)
    print("Feature build complete")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print(f"14-day payer rate: {profile['payer_rate_14d']:.4f}")
    print(f"30-day payer rate: {profile['payer_rate_30d']:.4f}")
    print(f"Wrote: {output}")


if __name__ == "__main__":
    main()
