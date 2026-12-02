"""
Attention rollout of the linear probing features of a cohort, with the arguments of feature extraction.

A saved sample is not run again. See --explain_max_samples and --explain_subject_id.
"""

from cehrgpt.explainability.attention_rollout import (
    compute_token_importance,
    uniform_attention_baseline,
)
from cehrgpt.explainability.cohort_runner import Explainer, num_probe_layers_of, run


class AttentionRollout(Explainer):
    name = "attention_rollout"
    # Only the eager attention computes the attention weights
    attn_implementation = "eager"

    def setup(self, model, cehrgpt_args, output_dir):
        super().setup(model, cehrgpt_args, output_dir)
        # The attention matrices of a packed row are of its length squared
        if cehrgpt_args.sample_packing:
            raise ValueError("The attention rollout does not support --sample_packing")

    def explain(self, batch):
        return {
            "importance": compute_token_importance(self.model, batch, target=self.target),
            "baseline_importance": uniform_attention_baseline(
                batch["attention_mask"], len(self.model.cehrgpt.h), num_probe_layers_of(self.model, self.target)
            ),
        }


def main():
    run(AttentionRollout())


if __name__ == "__main__":
    main()
