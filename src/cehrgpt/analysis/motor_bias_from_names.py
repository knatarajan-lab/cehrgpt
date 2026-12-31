"""
Can the biases of a MOTOR task be predicted from the name of its concept?

The MOTOR head has, for every task, a bias (the overall rate of the task, which starts at the
log2 of the rate that the tokenizer keeps) and a bias per time piece (how the rate changes with
the time since the prediction). Both are learned per task, so a concept that is not a task has
neither. This fits a ridge regression from the embedding of the task names to the log2 rate of
the tokenizer and, with --model_path, to the biases of a trained model, on most tasks, and
reports how much of their variance it explains on tasks that were held out, next to the same
regression on shuffled names.

It reads the task rates and concept names of the tokenizer and the weights of the head, no
patient data.

Usage:
    python -m cehrgpt.analysis.motor_bias_from_names --tokenizer_path TOKENIZER \
        --pretrained_embedding_path EMBEDDINGS --model_path MODEL --output_file biases.json
"""

import argparse
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from cehrgpt.models.concept_name_encoder import ConceptNameEncoder
from cehrgpt.models.pretrained_embeddings import PretrainedEmbeddings
from cehrgpt.tokenization.tokenization_cehrgpt import CehrGptTokenizer
from cehrgpt.tools.zero_shot_motor_predictions import load_head_state


def held_out_r2(vectors: np.ndarray, targets: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """The R2 of every target column on the held-out tasks, of a ridge regression fitted on the others."""
    model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(vectors[train], targets[train])
    r2 = r2_score(targets[test], model.predict(vectors[test]), multioutput="raw_values")
    # a bias that is the same for every held-out task has nothing to explain
    return np.where(targets[test].std(axis=0) > 0, r2, np.nan)


def main(args):
    tokenizer = CehrGptTokenizer.from_pretrained(args.tokenizer_path)
    codes = sorted(tokenizer._motor_time_to_event_codes)
    # (tasks, 1 or 2 + pieces): the log2 rate of the tokenizer, then the task bias and the bias of every time piece
    targets = np.log2(np.asarray(tokenizer.get_motor_task_prevalence_rates(), dtype=np.float64))[:, None]
    if args.model_path:
        state = load_head_state(args.model_path)
        learned = [state["task_layer.bias"].float().numpy()[:, None], state["task_time_bias"][0].float().numpy().T]
        assert len(codes) == len(learned[0]), "The tokenizer and the model have different MOTOR tasks"
        targets = np.concatenate([targets] + learned, axis=1)
    names = tokenizer.concept_name_mapping
    source = PretrainedEmbeddings(args.pretrained_embedding_path)
    if source.exists:
        rows = source.reverse_concept_id_map
        kept = [i for i, code in enumerate(codes) if code in rows]
        vectors = source.pretrained_embeddings[[rows[codes[i]] for i in kept]]
    else:
        kept = [i for i, code in enumerate(codes) if isinstance(names.get(code), str)]
        encoder = ConceptNameEncoder(args.encoder, trust_remote_code=True)
        vectors = encoder.embed([names[codes[i]] for i in kept], args.batch_size).numpy()
    targets = targets[kept]
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(kept))
    n_test = int(len(kept) * args.test_fraction)
    test, train = order[:n_test], order[n_test:]
    r2 = held_out_r2(vectors, targets, train, test)
    # the same vectors given to the wrong tasks: what the regression finds without the names
    shuffled = held_out_r2(vectors[rng.permutation(len(kept))], targets, train, test)
    def column(i):
        return {"r2": float(r2[i]), "r2_shuffled_names": float(shuffled[i]), "std": float(targets[:, i].std())}

    result = {
        "num_tasks": len(codes),
        "num_tasks_with_a_name": len(kept),
        "num_held_out": n_test,
        "log2_rate_of_the_tokenizer": column(0),
    }
    if args.model_path:
        result["task_bias"] = column(1)
        result["time_bias"] = {
            "mean_r2": float(np.nanmean(r2[2:])),
            "mean_r2_shuffled_names": float(np.nanmean(shuffled[2:])),
            "r2_per_time_piece": [float(v) for v in r2[2:]],
            "std_per_time_piece": [float(v) for v in targets[:, 2:].std(axis=0)],
        }
    print(json.dumps(result, indent=2))
    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(result, f, indent=2)
    return result


def create_arg_parser():
    parser = argparse.ArgumentParser(description="Predict the biases of the MOTOR tasks from the task names")
    parser.add_argument("--tokenizer_path", required=True, help="Tokenizer folder")
    parser.add_argument("--model_path", default=None, help="Pretrained CEHR-GPT folder with a MOTOR head, to predict its learned biases too")
    parser.add_argument("--pretrained_embedding_path", default=None, help="A folder of pretrained embeddings to take the vectors of the task names from; without it the names are embedded with --encoder")
    parser.add_argument("--encoder", default="dunzhang/stella_en_1.5B_v5", help="The encoder of the Hugging Face hub that embeds the task names")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--test_fraction", type=float, default=0.2, help="The share of the tasks that is held out")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_file", default=None)
    return parser


if __name__ == "__main__":
    main(create_arg_parser().parse_args())
