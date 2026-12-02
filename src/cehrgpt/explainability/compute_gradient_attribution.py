"""
Input x gradient of the linear probe on the global features of a cohort, with the arguments of
compute_attention_rollout. --output_dir is the folder of the probe (feature_processor_global.pickle, logistic_global/).

importance is the absolute attribution of a token over their sum, attribution the signed one.
"""

import glob

import pandas as pd

from cehrgpt.explainability.compute_attention_rollout import run
from cehrgpt.explainability.gradient_attribution import input_x_gradient, load_probe


def gradient_explainer(model, target: str, num_probe_layers: int, output_dir):
    if target != "global":
        raise ValueError("The gradient attribution explains the global features only")
    weight, bias = load_probe(output_dir)

    def explain(batch):
        attribution, probability = input_x_gradient(model, batch, weight, bias)
        real = batch["attention_mask"].bool()
        return {
            "importance": attribution.abs() / attribution.abs().sum(dim=-1, keepdim=True),
            # Every token the same: lift is the importance over an even spread
            "baseline_importance": real / real.sum(dim=-1, keepdim=True),
            "attribution": attribution,
            "predicted_boolean_probability": probability,
        }

    return explain


def main():
    output_folder = run("gradient_attribution", None, gradient_explainer)
    predictions = glob.glob(str(output_folder.parent / "logistic_global" / "test_predictions" / "*.parquet"))
    samples = glob.glob(str(output_folder / "test" / "*.parquet"))
    if predictions and samples:
        columns = ["subject_id", "prediction_time", "predicted_boolean_probability"]
        both = pd.concat(pd.read_parquet(f, columns=columns) for f in samples).merge(
            pd.concat(pd.read_parquet(f, columns=columns) for f in predictions),
            on=["subject_id", "prediction_time"],
        )
        difference = both.predicted_boolean_probability_x - both.predicted_boolean_probability_y
        # The saved predictions are of the features as they were extracted, in their dtype
        print(f"Probability against the saved predictions of {len(both)} samples: max difference {difference.abs().max():.4f}")


if __name__ == "__main__":
    main()
