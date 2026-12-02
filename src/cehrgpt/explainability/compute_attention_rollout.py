"""
Attention rollout of the linear probing features of a cohort, with the arguments of feature extraction.

A saved sample is not run again. See --attention_rollout_max_samples and --attention_rollout_subject_id.
"""

from pathlib import Path

from cehrgpt.explainability.attention_rollout import (
    compute_token_importance,
    uniform_attention_baseline,
)
from cehrgpt.explainability.cohort_runner import run


def rollout_explainer(model, target: str, num_probe_layers: int, output_dir: Path):
    return lambda batch: {
        "importance": compute_token_importance(model, batch, target=target),
        "baseline_importance": uniform_attention_baseline(
            batch["attention_mask"], len(model.cehrgpt.h), num_probe_layers
        ),
    }


def main():
    # Only the eager attention computes the attention weights
    run("attention_rollout", "eager", rollout_explainer)


if __name__ == "__main__":
    main()
