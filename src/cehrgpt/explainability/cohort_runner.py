"""
Explains the samples of a cohort with a method, with the arguments of feature extraction: the token importance of
every sample and the summary of the concepts.

A saved sample is not run again. See --explain_max_samples and --explain_subject_id.
"""

import glob
import json
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import DatasetDict, concatenate_datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.utils import logging

from cehrgpt.data.hf_cehrgpt_dataset_collator import CehrGptDataCollator, SamplePackingCehrGptDataCollator
from cehrgpt.data.sample_packing_sampler import SamplePackingBatchSampler
from cehrgpt.gpt_utils import DEMOGRAPHIC_PROMPT_SIZE
from cehrgpt.models.hf_cehrgpt import CEHRGPT2LMHeadModel
from cehrgpt.models.special_tokens import LINEAR_PROB_TOKEN, RANDOM_TOKEN
from cehrgpt.runners.data_utils import get_torch_dtype
from cehrgpt.runners.gpt_runner_util import parse_runner_args
from cehrgpt.runners.multi_gpu_util import resolve_gpu_ids
from cehrgpt.tokenization.tokenization_cehrgpt import CehrGptTokenizer
from cehrgpt.tools.linear_prob.compute_cehrgpt_features import (
    _load_or_create_prepared_dataset,
    rows_without_features,
    select_rows,
)
from cehrgpt.tools.linear_prob.feature_io import AsyncParquetWriter

LOG = logging.get_logger("transformers")


class ConceptImportanceAggregator:
    """
    Adds the token importance of the samples up per concept: the sum over its occurrences in a sample.

    lift, the importance over the uniform baseline, is the column to rank concepts on.
    """

    def __init__(self):
        self.num_samples = 0
        self.num_positive = 0
        # Per concept: the samples it is in, its importance, its baseline, its importance in positive samples,
        # and its signed attribution in all and in positive samples when the method has one
        self._totals = defaultdict(lambda: np.zeros(6))
        self._signed = False

    def add(
        self,
        concept_ids: Sequence[str],
        importance: Sequence[float],
        baseline_importance: Sequence[float],
        label: bool,
        attribution: Optional[Sequence[float]] = None,
    ) -> None:
        self._signed = self._signed or attribution is not None
        per_concept = (
            pd.DataFrame(
                {
                    "concept_id": list(concept_ids),
                    "importance": np.asarray(importance, dtype=np.float64),
                    "baseline": np.asarray(baseline_importance, dtype=np.float64),
                    "attribution": 0.0 if attribution is None else np.asarray(attribution, dtype=np.float64),
                }
            )
            .groupby("concept_id", sort=False)
            .sum()
        )
        self.num_samples += 1
        self.num_positive += int(label)
        for concept_id, row in per_concept.iterrows():
            self._totals[concept_id] += (
                1,
                row["importance"],
                row["baseline"],
                row["importance"] * label,
                row["attribution"],
                row["attribution"] * label,
            )

    def to_frame(self) -> pd.DataFrame:
        counts, importance, baseline, positive, signed, signed_positive = (
            np.array(list(self._totals.values())).reshape(-1, 6).T
        )
        num_negative = self.num_samples - self.num_positive
        frame = pd.DataFrame(
            {
                "concept_id": list(self._totals),
                "num_samples": counts.astype(np.int64),
                "mean_importance": importance / self.num_samples,
                "mean_importance_when_present": importance / counts,
                "mean_baseline_when_present": baseline / counts,
                "lift": importance / baseline,
                "mean_importance_positive": positive / self.num_positive if self.num_positive else np.nan,
                "mean_importance_negative": (importance - positive) / num_negative if num_negative else np.nan,
            }
        )
        if self._signed:
            # Signed: above 0 the concept raises the logit of the probe, below 0 it lowers it
            frame["mean_attribution"] = signed / self.num_samples
            frame["mean_attribution_when_present"] = signed / counts
            frame["mean_attribution_positive"] = signed_positive / self.num_positive if self.num_positive else np.nan
            frame["mean_attribution_negative"] = (signed - signed_positive) / num_negative if num_negative else np.nan
        return frame.sort_values("mean_importance", ascending=False, ignore_index=True)


def select_samples(
    splits: DatasetDict, subject_ids: Optional[List[int]], max_samples: Optional[int], seed: int
) -> DatasetDict:
    """The samples of the subjects, then a random max_samples of every split, in the stored order."""
    selected = {}
    missing = set(subject_ids or [])
    for split, dataset in splits.items():
        if subject_ids:
            person_ids = dataset["person_id"]
            missing -= set(person_ids)
            dataset = dataset.select(np.flatnonzero(np.isin(person_ids, subject_ids)))
        if max_samples:
            # The start of a seeded shuffle: a later run with more samples extends the same set
            shuffled = np.random.default_rng(seed).permutation(len(dataset))
            dataset = dataset.select(np.sort(shuffled[:max_samples]))
        selected[split] = dataset
    if missing:
        raise ValueError(f"No sample of the subjects {sorted(missing)} in the cohort")
    return DatasetDict(selected)


def value_text(tokenizer, concept_id: str, value: str) -> str:
    """The value the model sees: a bin as its range in the most common unit, else the value token."""
    stats = tokenizer._numeric_event_statistics
    if not value.startswith("BIN:") or concept_id not in stats._concept_unit_mapping:
        return value
    units = stats._concept_unit_mapping[concept_id]
    unit = units[int(np.argmax(stats._concept_prob_mapping[concept_id]))]
    bins = stats._lab_stats_mapping[(concept_id, unit)]["bins"]
    index = value.split(":")[1]
    # BIN:unknown, or a bin the statistics do not have
    if not index.isnumeric() or int(index) >= len(bins):
        return value
    index = int(index)
    return f"{bins[index]['start_val']:.4g} to {bins[index]['end_val']:.4g} {unit}"


def patient_of_tokens(real: torch.Tensor) -> torch.Tensor:
    """
    (batch, T) the patient of every token, numbered from 1 over the batch in the order of the samples, 0 on padding.

    A patient is a run of real tokens: a row has one, a row of sample packing several with a padding between them.
    """
    starts = real.clone()
    starts[:, 1:] &= ~real[:, :-1]
    return starts.flatten().cumsum(0).view_as(real) * real


def write_samples(model, tokenizer, data_loader, explain, folder: Path) -> None:
    """
    Writes the token importance of the samples of the loader into the folder, a file per batch.

    explain gives the columns of a batch: (batch, T) scores of the tokens or a value of every sample.
    """
    with AsyncParquetWriter() as writer:
        for batch in tqdm(data_loader, desc=f"Token importance into {folder}"):
            person_ids = batch.pop("person_id").numpy().astype(int).reshape(-1)
            prediction_time_posix = batch.pop("index_date").numpy().reshape(-1)
            labels = batch.pop("classifier_label").numpy().astype(bool).reshape(-1)
            # The model does not take these
            for column in ("age_at_index", "epoch_times", "ages"):
                batch.pop(column, None)
            batch = {k: v.to(model.device) for k, v in batch.items()}
            patients = patient_of_tokens(batch["attention_mask"].bool().cpu())
            masks = [patients == i + 1 for i in range(len(person_ids))]
            input_ids = batch["input_ids"].cpu()
            concept_ids = [tokenizer.convert_ids_to_tokens(input_ids[mask].tolist()) for mask in masks]
            # The value of every numeric or categorical event, None for the other tokens
            values = [[None] * len(c) for c in concept_ids]
            if "value_indicators" in batch:
                indicators, value_ids = batch["value_indicators"].cpu(), batch["values"].cpu()
                for i, mask in enumerate(masks):
                    for j in np.flatnonzero(indicators[mask].numpy()):
                        value = tokenizer.decode_value([int(value_ids[mask][j])], skip_special_tokens=False)[0]
                        values[i][j] = value_text(tokenizer, concept_ids[i][j], value)
            columns = {name: column.cpu() for name, column in explain(batch).items()}
            rollout_pd = pd.DataFrame(
                {
                    "subject_id": person_ids,
                    "prediction_time": [
                        datetime.fromtimestamp(t, tz=timezone.utc).replace(tzinfo=None)
                        for t in prediction_time_posix
                    ],
                    "prediction_time_posix": prediction_time_posix,
                    "boolean_value": labels,
                    # Aligned to the input tokens of the patient, padding left out
                    "concept_ids": concept_ids,
                    "values": values,
                    **{
                        name: [column[mask].numpy() for mask in masks] if column.dim() == 2 else column.numpy()
                        for name, column in columns.items()
                    },
                }
            )
            writer.write(rollout_pd, folder / f"{uuid.uuid4()}.parquet")


def num_probe_layers_of(model, target: str) -> int:
    # A model from before the probe module has no linear_prob
    probe = getattr(model, "linear_prob", None)
    return len(probe.linear_prob) if target == "global" and probe is not None else 0


class Explainer:
    """A method that scores the input tokens of a batch; run() writes its scores for the samples of a cohort."""

    # The samples go into <output_dir>/<name>_<target>
    name: str
    attn_implementation: Optional[str] = None

    def setup(self, model, cehrgpt_args, output_dir: Path) -> None:
        """Once, before the first batch."""
        self.model = model
        self.target = cehrgpt_args.explain_target

    def explain(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        The columns of a batch: (batch, T) scores of the tokens or a value of every sample.

        importance and baseline_importance are required, any other column is saved as it is.
        """
        raise NotImplementedError

    def finish(self, output_folder: Path) -> None:
        """Once, after the samples and the summaries are written."""


def run(explainer: Explainer) -> None:
    """Explains the samples of a cohort with the explainer into <output_dir>/<name>_<target>."""
    method = explainer.name
    cehrgpt_args, data_args, model_args, training_args = parse_runner_args()
    if cehrgpt_args.gpu_ids:
        # CUDA has not been initialized yet, so this pins the first of the requested GPUs
        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_gpu_ids(cehrgpt_args.gpu_ids)[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = cehrgpt_args.explain_target
    output_folder = Path(training_args.output_dir) / f"{method}_{target}"
    info_file = output_folder / f"{method}_info.json"

    cehrgpt_tokenizer = CehrGptTokenizer.from_pretrained(model_args.tokenizer_name_or_path)
    cehrgpt_model = (
        CEHRGPT2LMHeadModel.from_pretrained(
            model_args.model_name_or_path,
            attn_implementation=explainer.attn_implementation,
            torch_dtype=get_torch_dtype(model_args.torch_dtype),
        )
        .eval()
        .to(device)
    )
    for additional_token in [LINEAR_PROB_TOKEN, RANDOM_TOKEN]:
        if additional_token not in cehrgpt_tokenizer.get_vocab():
            cehrgpt_tokenizer.add_tokens(additional_token)
        if cehrgpt_tokenizer.vocab_size > cehrgpt_model.config.vocab_size:
            cehrgpt_model.resize_token_embeddings(cehrgpt_tokenizer.vocab_size)

    processed_dataset, cehrgpt_tokenizer, _, _ = _load_or_create_prepared_dataset(
        cehrgpt_args, data_args, model_args, training_args, cehrgpt_tokenizer
    )
    # Where feature extraction cuts a patient
    max_length = cehrgpt_model.config.max_position_embeddings
    collator_class = CehrGptDataCollator
    if cehrgpt_args.sample_packing:
        collator_class = partial(SamplePackingCehrGptDataCollator, cehrgpt_args.max_tokens_per_batch, max_length)
    data_collator = collator_class(
        tokenizer=cehrgpt_tokenizer,
        max_length=cehrgpt_args.max_tokens_per_batch if cehrgpt_args.sample_packing else max_length,
        include_values=cehrgpt_model.config.include_values,
        pretraining=False,
        include_ttv_prediction=False,
        use_sub_time_tokenization=False,
        include_demographics=cehrgpt_args.include_demographics,
        add_linear_prob_token=cehrgpt_args.add_random_token,
    )
    info = {
        "target": target,
        "model_name_or_path": os.path.abspath(os.path.expanduser(model_args.model_name_or_path)),
        "max_length": max_length,
        "num_decoder_layers": len(cehrgpt_model.cehrgpt.h),
        "num_probe_layers": num_probe_layers_of(cehrgpt_model, target),
    }
    # A run adds to the samples that are saved, so they must come from the same model and length
    if info_file.exists() and not info.items() <= json.loads(info_file.read_text()).items():
        raise ValueError(f"{output_folder} holds the samples of other settings than {info}")

    splits = DatasetDict(
        {
            "train": concatenate_datasets(
                [processed_dataset[s] for s in ("train", "validation") if s in processed_dataset]
            )
        }
    )
    if "test" in processed_dataset:
        splits["test"] = processed_dataset["test"]
    splits = select_samples(
        splits,
        cehrgpt_args.explain_subject_id,
        cehrgpt_args.explain_max_samples,
        training_args.seed,
    )
    # What this run selected, saved or not: the summary of a cohort run is over these
    selected = {
        split: set(zip(dataset["person_id"], map(int, dataset["index_date"])))
        for split, dataset in splits.items()
    }
    saved_files = os.path.join("*", "*.parquet")
    splits = select_rows(splits, rows_without_features(splits, str(output_folder), saved_files))

    output_folder.mkdir(parents=True, exist_ok=True)
    if not info_file.exists():
        info_file.write_text(json.dumps(info, indent=2))
    explainer.setup(cehrgpt_model, cehrgpt_args, Path(training_args.output_dir))
    num_samples = {}
    for split, dataset in splits.items():
        split_folder = output_folder / split
        if not len(dataset) and not split_folder.exists():
            continue
        split_folder.mkdir(parents=True, exist_ok=True)
        batch_sampler = None
        if cehrgpt_args.sample_packing:
            batch_sampler = SamplePackingBatchSampler(
                lengths=dataset["num_of_concepts"],
                max_tokens_per_batch=cehrgpt_args.max_tokens_per_batch,
                max_position_embeddings=max_length,
                seed=training_args.seed,
            )
        data_loader = DataLoader(
            dataset=dataset,
            batch_size=1 if batch_sampler else training_args.per_device_eval_batch_size,
            batch_sampler=batch_sampler,
            num_workers=training_args.dataloader_num_workers,
            collate_fn=data_collator,
            pin_memory=training_args.dataloader_pin_memory,
        )
        write_samples(cehrgpt_model, cehrgpt_tokenizer, data_loader, explainer.explain, split_folder)
        # The samples of some subjects are no summary of a cohort: the one that is there is left
        if cehrgpt_args.explain_subject_id:
            continue
        aggregator = ConceptImportanceAggregator()
        for file in glob.glob(str(split_folder / "*.parquet")):
            for row in pd.read_parquet(file).itertuples():
                if (row.subject_id, int(row.prediction_time_posix)) in selected[split]:
                    # Without the prompt, the importance and baseline of the rest are renormalized to sum to 1.
                    # A patient cut without --include_demographics starts at a visit and has no prompt
                    has_prompt = str(row.concept_ids[0]).startswith("year:")
                    skip = DEMOGRAPHIC_PROMPT_SIZE if cehrgpt_args.explain_exclude_prompt and has_prompt else 0
                    importance, baseline = row.importance[skip:], row.baseline_importance[skip:]
                    aggregator.add(
                        row.concept_ids[skip:],
                        importance / importance.sum(),
                        baseline / baseline.sum(),
                        row.boolean_value,
                        # Only the gradient attribution has it
                        row.attribution[skip:] if "attribution" in row._fields else None,
                    )
        suffix = "_no_prompt" if skip else ""
        aggregator.to_frame().to_csv(output_folder / f"{split}_concept_importance{suffix}.csv", index=False)
        num_samples[split] = aggregator.num_samples

    if not cehrgpt_args.explain_subject_id:
        info_file.write_text(json.dumps({**info, "num_samples": num_samples}, indent=2))
    explainer.finish(output_folder)
    LOG.info("The %s is in %s", method, output_folder)
