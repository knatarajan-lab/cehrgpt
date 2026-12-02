"""
Input x gradient for the linear probe on the global features of CEHR-GPT.

The scores are signed: how much a token moves the logit of the probe, to first order.
"""

import pickle
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn


def fold_probe(feature_scaler, logistic) -> Tuple[torch.Tensor, torch.Tensor]:
    """The standard scaler and the logistic regression of sklearn as one weight and bias on the raw features."""
    weight = logistic.coef_[0] / feature_scaler.scale_
    bias = logistic.intercept_[0] - (weight * feature_scaler.mean_).sum()
    return torch.tensor(weight, dtype=torch.float32), torch.tensor(bias, dtype=torch.float32)


def load_probe(output_dir: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    """The probe that train_with_cehrgpt_features saved for the global features in output_dir."""
    with open(output_dir / "feature_processor_global.pickle", "rb") as f:
        feature_scaler = pickle.load(f)["feature_scaler"]
    with open(output_dir / "logistic_global" / "model.pickle", "rb") as f:
        return fold_probe(feature_scaler, pickle.load(f))


def input_x_gradient(
    model: nn.Module, model_inputs: Dict[str, torch.Tensor], weight: torch.Tensor, bias: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    (batch, T) attribution of every input token to the logit of the probe, and the (batch,) probability.

    A row holds one patient. The embedding of a token is the one of its concept and value together.
    """
    captured = []
    # The dropout is the first layer after the input embeddings, and does nothing in eval
    handle = model.cehrgpt.drop.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        with torch.enable_grad():
            output = model(**model_inputs, output_hidden_states=True)
    finally:
        handle.remove()
    real = model_inputs["attention_mask"].bool()
    rows = torch.arange(real.shape[0], device=real.device)
    # The last token of the patient, where the features of the linear probing are taken
    positions = real.shape[1] - 1 - real.flip(-1).int().argmax(dim=-1)
    # As in feature extraction: a model without the probe module has its last decoder state as global features
    states = output.linear_prob_hidden_states if output.linear_prob_hidden_states is not None else output.hidden_states[-1]
    features = states[rows, positions].float()
    logits = features @ weight.to(features.device) + bias.to(features.device)
    embeddings = captured[0]
    (gradient,) = torch.autograd.grad(logits.sum(), embeddings)
    attribution = (gradient * embeddings).sum(dim=-1).float() * real
    return attribution.detach(), torch.sigmoid(logits).detach()
