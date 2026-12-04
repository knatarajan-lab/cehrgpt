"""
Precision among the top n% of the predictions, ranked by predicted probability.

A high ROC-AUC does not mean the highest-scored samples are mostly positives when the outcome is
rare. This reports the share of positives among the top 1%, 5% and 10% of the predictions, next to
the prevalence, which is the precision of a random ranking.

It reads the same parquet files as bootstrap_ci.py: the columns boolean_value and
predicted_boolean_probability of a linear probing or a zero-shot run.

Usage:
    python -m cehrgpt.tools.precision_at_top_n \
        --predictions <output_dir>/logistic/test_predictions \
        --output_file <output_dir>/logistic/precision_at_top_n.json
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from cehrgpt.tools.bootstrap_ci import read_predictions


def precision_at_top_percents(
    y: Sequence[int], score: Sequence[float], top_percents: Sequence[float]
) -> Dict[str, Any]:
    """Return the number of labels, the prevalence, and k and the precision of every top n%."""
    y = np.asarray(y)
    # Stable sort, so tied scores keep the order of the predictions
    ranked = y[np.argsort(-np.asarray(score, dtype=float), kind="stable")]
    result: Dict[str, Any] = {"n_labels": len(y), "prevalence": float(y.mean())}
    for percent in top_percents:
        # At least one prediction, and no float error such as 5% of 100 giving 5.000000000000001
        k = max(1, math.ceil(round(len(y) * percent / 100, 6)))
        result[f"top_{percent:g}%"] = {"k": k, "precision": float(ranked[:k].mean())}
    return result


def create_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Precision among the top n% of the predictions"
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="Parquet files or folders (searched recursively) with the columns subject_id, "
        "boolean_value and predicted_boolean_probability",
    )
    parser.add_argument(
        "--output_file", help="Write the result to this json file (optional)"
    )
    parser.add_argument(
        "--top_percents",
        type=float,
        nargs="+",
        default=[1, 5, 10],
        help="The top n%% of the predictions to compute the precision of",
    )
    return parser


def main(args: argparse.Namespace) -> Dict[str, Any]:
    _, y, score = read_predictions(args.predictions)
    result = precision_at_top_percents(y, score, args.top_percents)
    print(f"n={result['n_labels']:,} prevalence={100 * result['prevalence']:.1f}%")
    for percent in args.top_percents:
        top = result[f"top_{percent:g}%"]
        print(
            f"top {percent:g}% (k={top['k']:,}): precision {100 * top['precision']:.1f}%"
        )
    if args.output_file:
        output_file = Path(args.output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(result, indent=2))
        print(f"Wrote {output_file}")
    return result


if __name__ == "__main__":
    main(create_arg_parser().parse_args())
