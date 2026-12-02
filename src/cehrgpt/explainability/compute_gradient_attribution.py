"""
Input x gradient of the linear probe on the global features of a cohort, with the arguments of
compute_attention_rollout. --gradient_attribution_probe_dir is the folder of the probe on the global features
(feature_processor.pickle and model.pickle, as in logistic_global/).

importance is the absolute attribution of a token over their sum, attribution the signed one.
--gradient_attribution_test_predictions compares the probabilities with the saved predictions of the probe.
"""

import glob
import os
from pathlib import Path

import pandas as pd
import torch

from cehrgpt.explainability.cohort_runner import Explainer, patient_of_tokens, run
from cehrgpt.explainability.gradient_attribution import input_x_gradient, load_probe


# The saved predictions are of the features as they were extracted, in their dtype: 0.005 apart in bfloat16
PARITY_TOLERANCE = 0.02


class GradientAttribution(Explainer):
    name = "gradient_attribution"

    def setup(self, model, cehrgpt_args, output_dir):
        super().setup(model, cehrgpt_args, output_dir)
        if self.target != "global":
            raise ValueError("The gradient attribution explains the global features only")
        if not cehrgpt_args.gradient_attribution_probe_dir:
            raise ValueError("--gradient_attribution_probe_dir is required")
        self.weight, self.bias = load_probe(Path(cehrgpt_args.gradient_attribution_probe_dir))
        if len(self.weight) != model.config.n_embd:
            raise ValueError(f"The probe has {len(self.weight)} features, the global features {model.config.n_embd}")
        self.test_predictions = cehrgpt_args.gradient_attribution_test_predictions

    def explain(self, batch):
        attribution, probability = input_x_gradient(self.model, batch, self.weight, self.bias)
        patients = patient_of_tokens(batch["attention_mask"].bool())
        # Of every patient: the total of the absolute attribution and the number of tokens
        totals = torch.zeros(int(patients.max()) + 1, device=patients.device).index_add_(
            0, patients.flatten(), attribution.abs().flatten()
        )
        return {
            "importance": attribution.abs() / totals[patients],
            # Every token the same: lift is the importance over an even spread
            "baseline_importance": 1 / torch.bincount(patients.flatten())[patients],
            "attribution": attribution,
            "predicted_boolean_probability": probability,
        }

    def finish(self, output_folder):
        if not self.test_predictions:
            return
        columns = ["subject_id", "prediction_time", "predicted_boolean_probability"]
        predictions = glob.glob(os.path.join(self.test_predictions, "*.parquet"))
        samples = glob.glob(str(output_folder / "test" / "*.parquet"))
        if not predictions or not samples:
            raise ValueError(f"No parquet file in {self.test_predictions} or in {output_folder / 'test'}")
        both = pd.concat(pd.read_parquet(f, columns=columns) for f in samples).merge(
            pd.concat(pd.read_parquet(f, columns=columns) for f in predictions),
            on=["subject_id", "prediction_time"],
        )
        difference = (both.predicted_boolean_probability_x - both.predicted_boolean_probability_y).abs().max()
        print(f"Probability against the saved predictions of {len(both)} samples: max difference {difference:.4f}")
        if not difference <= PARITY_TOLERANCE:
            raise ValueError(f"The probe in torch is {difference:.4f} from the saved predictions")


def main():
    run(GradientAttribution())


if __name__ == "__main__":
    main()
