from typing import Dict, List, Optional, Tuple, Union

import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import Trainer
from transformers.trainer_utils import has_length, seed_worker
from transformers.utils import import_utils, logging

from cehrgpt.data.sample_packing_sampler import SamplePackingBatchSampler

DEFAULT_MAX_TOKENS_PER_BATCH = 16384

LOG = logging.get_logger("transformers")

# Loss fields exposed by CehrGptCausalLMOutput that we want to log separately.
_CEHRGPT_SUB_LOSSES = [
    "token_loss",
    "time_token_loss",
    "time_to_visit_loss",
    "token_value_loss",
    "motor_tte_loss",
    "open_vocab_loss",
    "age_at_vs_loss",
    "year_at_vs_loss",
]


class CehrGptTrainer(Trainer):
    """Trainer that logs individual CEHR-GPT loss components in addition to the total loss."""

    def __init__(self, *args, **kwargs):
        self.aux_loss_start_step = kwargs.pop("aux_loss_start_step", 0)
        self.aux_loss_warmup_steps = kwargs.pop("aux_loss_warmup_steps", 0)
        # The step the patient timeline QA loss starts at: MOTOR and CEHR-GPT train first
        self.open_vocab_start_step = kwargs.pop("open_vocab_start_step", 0)
        if self.open_vocab_start_step > 0:
            LOG.info("open_vocab_start_step: %s", self.open_vocab_start_step)
        self._sub_loss_accumulators = {
            "train": {"sums": {}, "counts": {}},
            "eval": {"sums": {}, "counts": {}},
        }
        self._sub_loss_context = "train"
        if self.aux_loss_start_step > 0:
            LOG.info("aux_loss_start_step: %s (overrides warmup)", self.aux_loss_start_step)
        elif self.aux_loss_warmup_steps > 0:
            LOG.info("aux_loss_warmup_steps: %s", self.aux_loss_warmup_steps)
        super().__init__(*args, **kwargs)

    def _aux_weight(self) -> float:
        """
        Returns the weight [0, 1] applied to auxiliary losses at the current step.

        - If aux_loss_start_step > 0: step function — 0 before the step, 1 at/after.
          This overrides aux_loss_warmup_steps.
        - Elif aux_loss_warmup_steps > 0: linear ramp from 0 → 1 over that many steps.
        - Otherwise: always 1 (no warmup).
        """
        if self.aux_loss_start_step > 0:
            return 1.0 if self.state.global_step >= self.aux_loss_start_step else 0.0
        if self.aux_loss_warmup_steps > 0:
            return min(1.0, self.state.global_step / self.aux_loss_warmup_steps)
        return 1.0

    def _open_vocab_active(self) -> bool:
        return self.state.global_step >= self.open_vocab_start_step

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # self.model is the model itself also when `model` is wrapped for distributed training
        if getattr(self.model, "open_vocab_head", None) is not None:
            self.model.open_vocab_active = self._open_vocab_active()
            # what the forward pass used; the step counter has moved on when the log is written
            self._last_open_vocab_active = self.model.open_vocab_active
        outputs = model(**inputs)
        loss = outputs.loss

        # During aux-loss warmup: keep only the token_loss contribution at step 0,
        # then linearly ramp in all auxiliary losses over aux_loss_warmup_steps.
        aux_weight = self._aux_weight()
        if aux_weight < 1.0 and outputs.token_loss is not None:
            model_config = self.model.config
            ntp_weight = getattr(model_config, "next_token_prediction_loss_weight", 1.0)
            freeze = getattr(model_config, "freeze_cehrgpt_generation_model", False)
            token_contribution = outputs.token_loss * ntp_weight * float(not freeze)
            aux_contribution = loss - token_contribution
            loss = token_contribution + aux_weight * aux_contribution

        # Training and evaluation have independent accumulators. In particular, an
        # unfinished training logging interval must never contaminate validation.
        accumulator = self._sub_loss_accumulators[self._sub_loss_context]
        for name in _CEHRGPT_SUB_LOSSES:
            value = getattr(outputs, name, None)
            if value is not None:
                accumulator["sums"][name] = (
                    accumulator["sums"].get(name, 0.0) + value.detach().item()
                )
                accumulator["counts"][name] = accumulator["counts"].get(name, 0) + 1

        return (loss, outputs) if return_outputs else loss

    # Defensive guard: HuggingFace find_labels() detects any forward parameter
    # ending in "_labels" and adds it to self.label_names.  When those tensors
    # are absent from the batch, has_labels=False → loss skipped → eval_loss
    # missing.  We renamed age_reconstruction_labels → age_reconstruction and
    # year_reconstruction_labels → year_reconstruction to avoid this, but keep
    # this override as a safety net for any future auxiliary label parameters.
    # Fix: strip any label_names entries that are absent from the batch so that
    # has_labels only requires the primary "labels" tensor to be present.
    def prediction_step(
        self,
        model,
        inputs: Dict[str, Union[torch.Tensor, any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        # Temporarily narrow label_names to only those keys present in this batch.
        saved_label_names = self.label_names
        self.label_names = [k for k in self.label_names if inputs.get(k) is not None]
        try:
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        finally:
            self.label_names = saved_label_names

    def _reset_sub_losses(self, context: str) -> None:
        self._sub_loss_accumulators[context] = {"sums": {}, "counts": {}}

    def _flush_sub_losses(self, logs, context: str) -> None:
        accumulator = self._sub_loss_accumulators[context]
        if accumulator["sums"]:
            for name, total in accumulator["sums"].items():
                count = accumulator["counts"].get(name, 1)
                logs[name] = round(total / count, 6)
        self._reset_sub_losses(context)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        """Evaluate with a fresh, evaluation-only set of loss accumulators."""
        self._sub_loss_context = "eval"
        self._reset_sub_losses("eval")
        try:
            return super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        finally:
            self._sub_loss_context = "train"

    def log(self, logs, *args, **kwargs):
        self._flush_sub_losses(logs, self._sub_loss_context)
        if getattr(self, "_last_open_vocab_active", None) is not None:
            logs["open_vocab_active"] = float(self._last_open_vocab_active)
        # Log the current aux weight so progress is visible in training logs.
        if self.aux_loss_start_step > 0 or self.aux_loss_warmup_steps > 0:
            logs["aux_loss_weight"] = round(self._aux_weight(), 4)
        super().log(logs, *args, **kwargs)


class SamplePackingTrainer(CehrGptTrainer):
    def __init__(self, *args, **kwargs):
        if "max_tokens_per_batch" in kwargs:
            self.max_tokens_per_batch = kwargs.pop("max_tokens_per_batch")
            LOG.info("max_tokens_per_batch: %s", self.max_tokens_per_batch)
        else:
            self.max_tokens_per_batch = DEFAULT_MAX_TOKENS_PER_BATCH
            LOG.info(
                "max_tokens_per_batch is not provided to SamplePackingTrainer and will default to %s",
                DEFAULT_MAX_TOKENS_PER_BATCH,
            )

        if "max_position_embeddings" in kwargs:
            self.max_position_embeddings = kwargs.pop("max_position_embeddings")
            LOG.info("max_position_embeddings: %s", self.max_position_embeddings)
        else:
            self.max_position_embeddings = self.max_tokens_per_batch
            LOG.info(
                "max_position_embeddings is not provided to SamplePackingTrainer and will default to %s",
                self.max_tokens_per_batch,
            )

        self.negative_sampling_probability = kwargs.pop(
            "negative_sampling_probability", None
        )
        if self.negative_sampling_probability:
            LOG.info(
                "negative_sampling_probability: %s", self.negative_sampling_probability
            )
        self.train_lengths = kwargs.pop("train_lengths", None)
        self.validation_lengths = kwargs.pop("validation_lengths", None)
        super().__init__(*args, **kwargs)
        # Packed batches have no fixed size, which accelerate cannot even out; the sampler gives every process the
        # same number of batches instead (num_batches_multiple_of)
        self.accelerator.even_batches = False

    def num_examples(self, dataloader: DataLoader) -> int:
        if has_length(dataloader):
            return len(dataloader)
        raise RuntimeError("DataLoader in SamplePackingTrainer must have length")

    def get_train_dataloader(self) -> DataLoader:
        """Returns the training dataloader with our custom batch sampler."""
        train_dataset = self.train_dataset

        if self.train_lengths is None:
            LOG.info("Started computing lengths for the train dataset")
            # Calculate lengths of all sequences in dataset
            if "num_of_concepts" in train_dataset.column_names:
                lengths = train_dataset["num_of_concepts"]
            else:
                lengths = [
                    len(sample["input_ids"])
                    for sample in train_dataset.select_columns("input_ids")
                ]

            LOG.info("Finished computing lengths for the train dataset")
        else:
            lengths = self.train_lengths

        data_collator = self.data_collator
        if import_utils.is_datasets_available() and isinstance(train_dataset, Dataset):
            train_dataset = self._remove_unused_columns(
                train_dataset, description="training"
            )
        else:
            data_collator = self._get_collator_with_removed_columns(
                data_collator, description="training"
            )

        labels = None
        if (
            self.negative_sampling_probability is not None
            and "classifier_label" in train_dataset.column_names
        ):
            labels = train_dataset["classifier_label"]

        # Create our custom batch sampler
        batch_sampler = SamplePackingBatchSampler(
            lengths=lengths,
            max_tokens_per_batch=self.max_tokens_per_batch,
            max_position_embeddings=self.max_position_embeddings,
            drop_last=self.args.dataloader_drop_last,
            seed=self.args.seed,
            # accelerate shards the batches; every rank must yield the same global batches
            num_replicas=1,
            rank=0,
            num_batches_multiple_of=self.accelerator.num_processes,
            negative_sampling_probability=self.negative_sampling_probability,
            labels=labels,
        )
        dataloader_params = {
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "batch_sampler": batch_sampler,
        }
        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def get_eval_dataloader(
        self, eval_dataset: Optional[Union[str, Dataset]] = None
    ) -> DataLoader:
        """
        Returns the evaluation [`~torch.utils.data.DataLoader`].

        Subclass and override this method if you want to inject some custom behavior.

        Args:
            eval_dataset (`str` or `torch.utils.data.Dataset`, *optional*):
                If a `str`, will use `self.eval_dataset[eval_dataset]` as the evaluation dataset. If a `Dataset`, will override `self.eval_dataset` and must implement `__len__`. If it is a [`~datasets.Dataset`], columns not accepted by the `model.forward()` method are automatically removed.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        # If we have persistent workers, don't do a fork bomb especially as eval datasets
        # don't change during training
        dataloader_key = eval_dataset if isinstance(eval_dataset, str) else "eval"
        if (
            hasattr(self, "_eval_dataloaders")
            and dataloader_key in self._eval_dataloaders
            and self.args.dataloader_persistent_workers
        ):
            return self.accelerator.prepare(self._eval_dataloaders[dataloader_key])

        eval_dataset = (
            self.eval_dataset[eval_dataset]
            if isinstance(eval_dataset, str)
            else eval_dataset if eval_dataset is not None else self.eval_dataset
        )

        if self.validation_lengths is None:
            LOG.info("Started computing lengths for the train dataset")
            # Calculate lengths of all sequences in dataset
            if "num_of_concepts" in eval_dataset.column_names:
                lengths = eval_dataset["num_of_concepts"]
            else:
                lengths = [len(sample["input_ids"]) for sample in eval_dataset]

            LOG.info("Finished computing lengths for the train dataset")
        else:
            lengths = self.validation_lengths

        data_collator = self.data_collator

        if import_utils.is_datasets_available() and isinstance(eval_dataset, Dataset):
            eval_dataset = self._remove_unused_columns(
                eval_dataset, description="evaluation"
            )
        else:
            data_collator = self._get_collator_with_removed_columns(
                data_collator, description="evaluation"
            )

        # Create our custom batch sampler
        batch_sampler = SamplePackingBatchSampler(
            lengths=lengths,
            max_tokens_per_batch=self.max_tokens_per_batch,
            max_position_embeddings=self.max_position_embeddings,
            drop_last=self.args.dataloader_drop_last,
            seed=self.args.seed,
            # accelerate shards the batches; every rank must yield the same global batches.
            # The few repeated batches that pad them to a multiple of the processes count twice in the eval loss.
            num_replicas=1,
            rank=0,
            num_batches_multiple_of=self.accelerator.num_processes,
            shuffle=False,
        )
        dataloader_params = {
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "batch_sampler": batch_sampler,
        }
        # accelerator.free_memory() will destroy the references, so
        # we need to store the non-prepared version
        eval_dataloader = DataLoader(eval_dataset, **dataloader_params)
        if self.args.dataloader_persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = eval_dataloader
            else:
                self._eval_dataloaders = {dataloader_key: eval_dataloader}

        return self.accelerator.prepare(eval_dataloader)
