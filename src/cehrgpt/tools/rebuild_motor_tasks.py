"""
Compute the ontology and the MOTOR tasks of a trained tokenizer again.

It takes the arguments of the pretraining run and reads the data as it was before tokenization.
Only the MOTOR task info, the ontology and the concept names of the tokenizer are written, so a
dataset tokenized with it stays valid.

Usage:
    python -m cehrgpt.tools.rebuild_motor_tasks pretrain_config.yaml
"""

import json
import os
import pickle

import datasets
from cehrbert.data_generators.hf_data_generator.meds_utils import CacheFileCollector
from transformers.utils import logging

from cehrgpt.models.tokenization_hf_cehrgpt import CehrGptTokenizer
from cehrgpt.runners.gpt_runner_util import parse_runner_args
from cehrgpt.runners.hf_cehrgpt_pretrain_runner import (
    _load_meds_dataset,
    _load_parquet_dataset,
    load_concept_names_and_ontology,
)
from cehrgpt.tokenization.tokenization_constants import (
    CONCEPT_MAPPING_FILE_NAME,
    MOTOR_TIME_TO_EVENT_TASK_INFO_FILE_NAME,
    ONTOLOGY_FILE_NAME,
)

LOG = logging.get_logger("transformers")


def main():
    cehrgpt_args, data_args, model_args, training_args = parse_runner_args()
    tokenizer_path = os.path.expanduser(model_args.tokenizer_name_or_path)
    tokenizer = CehrGptTokenizer.from_pretrained(tokenizer_path)

    if data_args.is_data_in_meds:
        dataset = _load_meds_dataset(
            data_args, cehrgpt_args, training_args, CacheFileCollector()
        )
    else:
        dataset = _load_parquet_dataset(data_args, cehrgpt_args, training_args)
    concept_name_mapping, ontology = load_concept_names_and_ontology(
        data_args, cehrgpt_args, dataset
    )

    # Only the MOTOR tasks, picked among the tokens of the existing tokenizer, are kept of this one
    rebuilt = CehrGptTokenizer.train_tokenizer(
        datasets.concatenate_datasets([dataset["train"], dataset["validation"]]),
        concept_name_mapping,
        data_args,
        num_motor_tasks=cehrgpt_args.num_motor_tasks,
        ontology=ontology,
        motor_ancestor_tasks=cehrgpt_args.motor_ancestor_tasks,
        vocabulary=set(tokenizer.get_vocab()),
    )

    with open(
        os.path.join(tokenizer_path, MOTOR_TIME_TO_EVENT_TASK_INFO_FILE_NAME), "wb"
    ) as f:
        pickle.dump(rebuilt._motor_task_info, f)
    if ontology is not None:
        with open(os.path.join(tokenizer_path, ONTOLOGY_FILE_NAME), "wb") as f:
            pickle.dump(ontology, f)
    with open(os.path.join(tokenizer_path, CONCEPT_MAPPING_FILE_NAME), "w") as f:
        # A task that is not a token has its name only in the new mapping
        json.dump(
            {**tokenizer._concept_name_mapping, **rebuilt._concept_name_mapping}, f
        )
    LOG.info("Rebuilt the ontology and the MOTOR tasks of %s", tokenizer_path)


if __name__ == "__main__":
    main()
