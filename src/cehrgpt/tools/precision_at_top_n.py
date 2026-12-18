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
        --output_file <output_dir>/logistic/precision_at_top_n.json \
        --plot_file <output_dir>/logistic/score_distribution.png
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from cehrgpt.tools.bootstrap_ci import compute_metrics, read_predictions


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


def plot_score_distribution(
    y: Sequence[int],
    score: Sequence[float],
    plot_file: str,
    title: Optional[str] = None,
    metrics: Optional[str] = None,
    bins: int = 50,
) -> None:
    """
    Save the predicted probabilities of the cases and of the controls as an image.

    The top panel is a histogram per group, the bottom panel one dot per prediction.
    """
    import matplotlib.pyplot as plt

    y, score = np.asarray(y), np.asarray(score, dtype=float)
    edges = np.linspace(score.min(), score.max(), bins + 1)
    # The height of the dots carries no information, it only spreads them out
    jitter = np.random.default_rng(0).random(len(y))
    fig, (hist_ax, dot_ax) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    # The controls first, so the fewer cases are drawn on top of them
    for label, name, color in ((0, "Controls", "#257de0"), (1, "Cases", "#f47230")):
        group = y == label
        # Density, because the controls far outnumber the cases
        hist_ax.hist(
            score[group],
            bins=edges,
            density=True,
            alpha=0.6,
            color=color,
            label=f"{name} (n={group.sum():,})",
        )
        dot_ax.scatter(score[group], jitter[group], s=4, alpha=0.6, color=color, lw=0)
    if title:
        fig.suptitle(title, y=0.96)
    if metrics:
        hist_ax.set_title(metrics, fontsize=9)
    hist_ax.set_ylabel("Density")
    hist_ax.spines[["top", "right"]].set_visible(False)
    hist_ax.legend(frameon=False)
    dot_ax.set_xlabel("Predicted probability")
    dot_ax.set_ylabel("One dot per prediction")
    dot_ax.set_yticks([])
    Path(plot_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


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
    parser.add_argument(
        "--plot_file",
        help="Save the score distributions of the cases and the controls to this image (optional)",
    )
    parser.add_argument(
        "--plot_title", help="The title of the plot, e.g. the task (optional)"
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
    if args.plot_file:
        roc_auc, pr_auc = compute_metrics(y, score)
        precisions = ", ".join(
            f"{percent:g}%: {100 * result[f'top_{percent:g}%']['precision']:.1f}%"
            for percent in args.top_percents
        )
        metrics = (
            f"ROC-AUC {roc_auc:.3f}   PR-AUC {pr_auc:.3f}   "
            f"Prevalence {100 * result['prevalence']:.1f}%\n"
            f"Precision at top {precisions}"
        )
        plot_score_distribution(y, score, args.plot_file, args.plot_title, metrics)
        print(f"Wrote {args.plot_file}")
    return result


if __name__ == "__main__":
    main(create_arg_parser().parse_args())
