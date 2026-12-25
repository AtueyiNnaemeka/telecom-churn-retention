"""Command line: train the model and save the bundle.

    python -m churn.train --data-dir data --out artifacts
    python -m churn.train --fast                       # skip cross-validated cut-offs
    python -m churn.train --expect-pr-auc 0.461        # fail if the notebook's test score is not reproduced
"""

import argparse
import json
import sys
from pathlib import Path

import joblib

from .data import ensure_data, load_labelled
from .model import train_bundle


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the churn model and save it with its segments and cut-offs.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--fast", action="store_true", help="use the notebook's cut-offs instead of 5-fold CV")
    ap.add_argument("--expect-pr-auc", type=float, help="fail unless test PR-AUC is within --tolerance of this")
    ap.add_argument("--tolerance", type=float, default=0.015)
    args = ap.parse_args(argv)

    df = load_labelled(ensure_data(args.data_dir))
    bundle = train_bundle(df, cv_thresholds=not args.fast)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "churn_model.joblib")
    (out / "metrics.json").write_text(json.dumps({**bundle["metrics"], "versions": bundle["versions"]}, indent=2))

    m = bundle["metrics"]
    print(f"Test PR-AUC {m['test_pr_auc']:.4f} | ROC-AUC {m['test_roc_auc']:.4f} | Brier {m['test_brier']:.4f}")
    print(f"Lift in top 10%: {m['test_lift'][0]['lift']:.2f} | cut-offs {bundle['thresholds']}")
    print(f"Saved {out / 'churn_model.joblib'}")

    if args.expect_pr_auc is not None:
        gap = abs(m["test_pr_auc"] - args.expect_pr_auc)
        if gap > args.tolerance:
            print(f"FAIL: test PR-AUC differs from the expected {args.expect_pr_auc} by {gap:.4f}")
            return 1
        print(f"OK: reproduces the expected test PR-AUC {args.expect_pr_auc} (difference {gap:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
