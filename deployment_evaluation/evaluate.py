"""
ROC-AUC and PR-AUC of the probes at each T, by follow-up window, with patient-level bootstrap intervals.

The patients scored at T are positives of a window of N years when they are diagnosed within N years of T.
Everyone else scored at T is a negative, also the patients diagnosed after the window. The window "all" counts
every later diagnosis. The labels come from the dx_date of the cohort, so no window needs new features.

Usage:
    python deployment_evaluation/evaluate.py --cohorts_dir <output>/cohorts --features_dir <output>/features \
        --output_file <output>/deployment_results.csv
"""

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from cehrgpt.tools.bootstrap_ci import bootstrap_confidence_intervals


def evaluate_year(cohort_file: Path, features_dir: Path, windows: List[str], n_boot: int) -> List[dict]:
    """One row per probe (logistic, logistic_global, logistic_local) and window of the cohort T<year>."""
    year = int(cohort_file.parent.name[1:])
    t = pd.Timestamp(year=year, month=1, day=1)
    cohort = pd.read_parquet(cohort_file, columns=["person_id", "index_date", "dx_date"])
    scored = cohort[cohort["index_date"] == t]
    rows = []
    for predictions in sorted(features_dir.glob("logistic*/test_predictions")):
        df = pd.read_parquet(predictions).merge(scored, left_on="subject_id", right_on="person_id")
        for window in windows:
            end = pd.Timestamp.max if window == "all" else t + pd.DateOffset(years=int(window))
            label = (df["dx_date"] <= end).astype(int)
            if label.nunique() < 2:
                print(f"T{year} {predictions.parent.name} window {window}: only one class, skipped")
                continue
            result = bootstrap_confidence_intervals(
                df["subject_id"], label, df["predicted_boolean_probability"], n_boot=n_boot
            )
            rows.append(
                {
                    "year": year,
                    "model": predictions.parent.name,
                    "window": window,
                    "n_positive": int(label.sum()),
                    "n_negative": int((label == 0).sum()),
                    **{k: v for k, v in result.items() if k.startswith(("roc_auc", "pr_auc")) and k != "pr_auc_kind"},
                }
            )
    return rows


def main(args):
    rows = []
    for cohort_file in sorted(Path(args.cohorts_dir).glob("T*/cohort.parquet")):
        features_dir = Path(args.features_dir) / cohort_file.parent.name
        rows += evaluate_year(cohort_file, features_dir, args.windows, args.n_boot)
    results = pd.DataFrame(rows)
    results.to_csv(args.output_file, index=False)
    print(results[["year", "model", "window", "n_positive", "n_negative", "roc_auc_text", "pr_auc_text"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deployment metrics by follow-up window")
    parser.add_argument("--cohorts_dir", required=True, help="The output folder of build_cohort.py")
    parser.add_argument("--features_dir", required=True, help="One folder of features and probes per T<year>")
    parser.add_argument("--output_file", required=True, help="The csv of the results")
    parser.add_argument(
        "--windows", nargs="+", default=["all", "1", "2", "3", "4", "5"], help="Years after T, or all"
    )
    parser.add_argument("--n_boot", type=int, default=1000)
    main(parser.parse_args())
