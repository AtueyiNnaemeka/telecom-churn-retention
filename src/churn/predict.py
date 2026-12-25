"""Command line: score a CSV of customers into a ranked contact list.

    python -m churn.predict --input data/cell2cellholdout.csv --output contact_list.csv
    python -m churn.predict --input new.csv --true-churn-rate 0.04   # correct probabilities to a real churn rate
"""

import argparse
import sys

import joblib

from .data import read_cell2cell
from .score import score


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score customers and write a contact list, highest value first.")
    ap.add_argument("--model", default="artifacts/churn_model.joblib")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="contact_list.csv")
    ap.add_argument("--true-churn-rate", type=float, help="real churn rate to correct probabilities to")
    ap.add_argument("--all", action="store_true", help="keep customers whose contact value is negative")
    args = ap.parse_args(argv)

    bundle = joblib.load(args.model)
    df = read_cell2cell(args.input)
    result = score(bundle, df, true_churn_rate=args.true_churn_rate)
    if "CustomerID" in df.columns:
        result.insert(0, "CustomerID", df["CustomerID"].values)
    if not args.all:
        result = result[result["expected_value_of_contact"] > 0]
    result = result.sort_values("expected_value_of_contact", ascending=False)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result):,} of {len(df):,} customers to {args.output} "
          f"({int(result['anomaly'].sum())} flagged for manual review)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
