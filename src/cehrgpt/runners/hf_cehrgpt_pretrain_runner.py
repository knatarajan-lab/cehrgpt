import hashlib
import os
import shutil
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import datasets
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from cehrbert.data_generators.hf_data_generator.meds_utils import CacheFileCollector
from cehrbert.runners.hf_runner_argument_dataclass import (
    DataTrainingArguments,
    ModelArguments,
)
from cehrbert.runners.runner_util import (
    generate_prepared_ds_path,
    get_last_hf_checkpoint,
    get_meds_extension_path,
)
from datasets import Dataset, DatasetDict, IterableDatasetDict, load_from_disk
from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, set_seed
from transformers.trainer_utils import IntervalStrategy, is_main_process
from transformers.utils import logging

from cehrgpt.data.hf_cehrgpt_dataset import create_cehrgpt_pretraining_dataset
from cehrgpt.data.parquet_loading import (
    UNUSED_PRETRAINING_COLUMNS,
    load_parquet_as_dataset,
)
from cehrgpt.data.hf_cehrgpt_dataset_collator import (
    CehrGptDataCollator,
    SamplePackingCehrGptDataCollator,
)
from cehrgpt.data.hf_cehrgpt_dataset_mapping import MedToCehrGPTDatasetMapping
from cehrgpt.data.meds_dataset import create_meds_dataset
from cehrgpt.models.config import CEHRGPTConfig
from cehrgpt.models.hf_cehrgpt import CEHRGPT2LMHeadModel
from cehrgpt.models.pretrained_embeddings import (
    PRETRAINED_EMBEDDING_EMBEDDER_FILE_NAME,
    PretrainedEmbeddings,
    read_embedder,
)
from cehrgpt.models.tokenization_hf_cehrgpt import CehrGptTokenizer
from cehrgpt.omop.ontology import Ontology
from cehrgpt.runners.data_utils import get_torch_dtype, load_patient_splits, filter_by_patient_ids
from cehrgpt.data.cache_cleanup import clean_up_dataset_caches
from cehrgpt.runners.gpt_runner_util import (
    parse_runner_args,
    resolve_attn_implementation,
)
from cehrgpt.runners.hf_gpt_runner_argument_dataclass import CehrGPTArguments
from cehrgpt.runners.sample_packing_trainer import CehrGptTrainer, SamplePackingTrainer
from cehrgpt.open_vocab.assets import (
    OpenVocabAssets,
    read_concept_counts,
    vocabulary_concept_ids,
)
from cehrgpt.open_vocab.question_encoder import require_same_embedder
from cehrgpt.tools.gpu_profile import GpuProfileCallback
from cehrgpt.tools.instability_probe import InstabilityProbe

LOG = logging.get_logger("transformers")


class CustomEarlyStoppingCallback(EarlyStoppingCallback):
    def check_metric_value(self, args, state, control, metric_value):
        # best_metric is set by code for load_best_model
        operator = np.greater if args.greater_is_better else np.less
        if state.best_metric is None or (
            operator(metric_value, state.best_metric)
            and abs(metric_value - state.best_metric) / state.best_metric
            > self.early_stopping_threshold
        ):
            self.early_stopping_patience_counter = 0
        else:
            self.early_stopping_patience_counter += 1


class StopAtStepCallback(TrainerCallback):
    """
    Evaluates, saves and stops at a step without shortening the learning rate schedule.

    A short run is then the start of the full run, so short runs of different
    hyperparameters rank them as the full runs would.
    """

    def __init__(self, stop_at_step: int):
        self.stop_at_step = stop_at_step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_at_step:
            control.should_evaluate = args.eval_strategy != IntervalStrategy.NO
            control.should_save = True
            control.should_training_stop = True
        return control


def tokenizer_exists(tokenizer_name_or_path: str) -> bool:
    # Try to load the pretrained tokenizer
    try:
        CehrGptTokenizer.from_pretrained(os.path.abspath(tokenizer_name_or_path))
        return True
    except Exception:
        LOG.info(f"The tokenizer does not exist at {tokenizer_name_or_path}")
        return False


def get_pretrained_embeddings(
    tokenizer: CehrGptTokenizer, cehrgpt_args: CehrGPTArguments
) -> Tuple[List[int], np.ndarray]:
    """
    The token ids that have a pretrained embedding, and their vectors.

    They are read from pretrained_embedding_path, so a tokenizer does not have to store them; without it,
    they are the ones a tokenizer already carries.
    """
    source = PretrainedEmbeddings(cehrgpt_args.pretrained_embedding_path)
    if not source.exists:
        return tokenizer.pretrained_token_ids, tokenizer.pretrained_embeddings
    rows = source.reverse_concept_id_map
    concepts = [token for token in tokenizer.get_vocab() if token in rows]
    vectors = source.pretrained_embeddings[[rows[concept] for concept in concepts]]
    return tokenizer.encode(concepts), vectors


def get_pretrained_motor_task_embeddings(
    tokenizer: CehrGptTokenizer, cehrgpt_args: CehrGPTArguments
) -> Tuple[List[int], np.ndarray]:
    """The MOTOR task ids whose concept has a vector in pretrained_embedding_path, and their vectors."""
    source = PretrainedEmbeddings(cehrgpt_args.pretrained_embedding_path)
    rows = source.reverse_concept_id_map if source.exists else {}
    codes = [code for code in tokenizer._motor_time_to_event_codes if code in rows]
    if not codes:
        raise ValueError(
            "tie_motor_task_embeddings: no MOTOR task has a vector in pretrained_embedding_path"
        )
    vectors = source.pretrained_embeddings[[rows[code] for code in codes]]
    return [tokenizer.get_motor_token_id(code) for code in codes], vectors


def load_concept_names_and_ontology(
    data_args: DataTrainingArguments,
    cehrgpt_args: CehrGPTArguments,
    dataset: Union[Dataset, DatasetDict],
) -> Tuple[Dict[str, str], Optional[Ontology]]:
    """The concept names of vocab_dir and, with motor_use_ontology, the ontology of the dataset."""
    if (
        cehrgpt_args.include_motor_time_to_event
        and cehrgpt_args.motor_use_ontology
        and not cehrgpt_args.vocab_dir
    ):
        raise RuntimeError(
            "The argument include_motor_time_to_event and motor_use_ontology are True, "
            "but vocab_dir is not specified"
        )

    ontology: Optional[Ontology] = None
    concept_name_mapping = {}
    if cehrgpt_args.vocab_dir:
        LOG.info("Loading concept data from disk at %s", cehrgpt_args.vocab_dir)
        concept_pd = pd.read_parquet(
            os.path.join(cehrgpt_args.vocab_dir, "concept")
        )
        for row in concept_pd.itertuples():
            concept_name_mapping[str(getattr(row, "concept_id"))] = getattr(
                row, "concept_name"
            )

        if cehrgpt_args.motor_use_ontology:
            LOG.info("Creating ontology for MOTOR TTE predictions")
            # The parent_codes of a MEDS dataset link its own codes to the vocabulary
            code_metadata_path = os.path.join(
                os.path.expanduser(data_args.data_folder), "metadata", "codes.parquet"
            )
            if not (data_args.is_data_in_meds and os.path.exists(code_metadata_path)):
                code_metadata_path = None
            ontology = Ontology(cehrgpt_args.vocab_dir, code_metadata_path)
            train_val_dataset = datasets.concatenate_datasets(
                [dataset["train"], dataset["validation"]]
            )
            ontology.prune_to_dataset(
                train_val_dataset,
                num_proc=data_args.preprocessing_num_workers,
                batch_size=data_args.preprocessing_batch_size,
                remove_ontologies={"SPL", "HemOnc", "LOINC"},
            )
    return concept_name_mapping, ontology


def load_and_create_tokenizer(
    data_args: DataTrainingArguments,
    model_args: ModelArguments,
    cehrgpt_args: CehrGPTArguments,
    dataset: Union[Dataset, DatasetDict],
) -> CehrGptTokenizer:
    # Try to load the pretrained tokenizer
    tokenizer_abspath = os.path.expanduser(model_args.tokenizer_name_or_path)
    if not tokenizer_exists(tokenizer_abspath):
        concept_name_mapping, ontology = load_concept_names_and_ontology(
            data_args, cehrgpt_args, dataset
        )

        LOG.info("Started training the tokenizer ...")
        train_val_dataset = datasets.concatenate_datasets(
            [dataset["train"], dataset["validation"]]
        )
        tokenizer = CehrGptTokenizer.train_tokenizer(
            train_val_dataset,
            concept_name_mapping,
            data_args,
            num_motor_tasks=(
                cehrgpt_args.num_motor_tasks
                if cehrgpt_args.include_motor_time_to_event
                else None
            ),
            apply_entropy_filter=cehrgpt_args.apply_entropy_filter,
            ontology=ontology,
            min_patient_count=cehrgpt_args.min_patient_count,
            motor_ancestor_tasks=cehrgpt_args.motor_ancestor_tasks,
        )
        LOG.info("Finished training the tokenizer ...")
        tokenizer.save_pretrained(tokenizer_abspath)
        LOG.info("Saved the tokenizer to %s", tokenizer_abspath)
        # The freshly trained tokenizer still owns the full lab statistics, MOTOR
        # metadata, and ontology in memory. Reloading the saved tokenizer converts
        # those large fields to lazy file references before the tokenizer is copied
        # into multiprocessing dataset mappings.
        tokenizer = CehrGptTokenizer.from_pretrained(tokenizer_abspath)
    else:
        LOG.info("The tokenizer exists and will be loaded from %s", tokenizer_abspath)
        tokenizer = CehrGptTokenizer.from_pretrained(tokenizer_abspath)
    return tokenizer


def setup_open_vocab(
    model: CEHRGPT2LMHeadModel,
    cehrgpt_args: CehrGPTArguments,
    tokenizer: CehrGptTokenizer,
    tokenizer_dir: str,
) -> Optional[OpenVocabAssets]:
    """
    Add the patient timeline QA head to the model if include_open_vocab is set, and return its assets.

    The head is new in a model that was trained without it, which is how it is meant to be used:
    train CEHR-GPT and MOTOR first, then continue from that checkpoint (continue_pretrain) with the head
    and open_vocab_start_step. A checkpoint that has the head only gets the question embeddings again.
    """
    if not cehrgpt_args.include_open_vocab:
        return None
    if not (
        cehrgpt_args.open_vocab_universe_dir
        and cehrgpt_args.open_vocab_embeddings_dir
        and cehrgpt_args.vocab_dir
    ):
        raise ValueError(
            "include_open_vocab needs open_vocab_universe_dir, open_vocab_embeddings_dir and vocab_dir (the OHDSI folder)"
        )
    if not getattr(model.config, "include_motor_time_to_event", False):
        raise ValueError(
            "include_open_vocab needs a model with the MOTOR head: the questions are asked at its "
            "prediction points. Set include_motor_time_to_event."
        )
    # The universe and the embeddings do not depend on a tokenizer; only here, where the run has one, are the
    # questions cut to the concepts of its vocabulary
    assets = OpenVocabAssets.build(
        universe_dir=cehrgpt_args.open_vocab_universe_dir,
        vocab_path=cehrgpt_args.vocab_dir,
        embeddings_dir=cehrgpt_args.open_vocab_embeddings_dir,
        token_ids=vocabulary_concept_ids(tokenizer.get_vocab()),
        concept_counts=(
            read_concept_counts([tokenizer_dir])
            if cehrgpt_args.open_vocab_min_patient_count > 0 or cehrgpt_args.open_vocab_count_power > 0
            else None
        ),
        min_patient_count=cehrgpt_args.open_vocab_min_patient_count,
    )
    config = model.config
    config.open_vocab_loss_weight = cehrgpt_args.open_vocab_loss_weight
    if model.open_vocab_head is None:
        config.include_open_vocab = True
        # kept with the model: a question is only embedded at inference by this encoder
        config.open_vocab_embedder = assets.embedder
        config.open_vocab_num_question_rows = assets.num_rows
        config.open_vocab_question_dim = assets.dim
        config.open_vocab_residual_dim = cehrgpt_args.open_vocab_residual_dim
        model.enable_open_vocab(assets.embeddings)
        LOG.info(
            "Added the patient timeline QA head: %s questions, %s dimensional embeddings, "
            "training from step %s",
            assets.num_rows,
            assets.dim,
            cehrgpt_args.open_vocab_start_step,
        )
    else:
        # the head has learnt the embeddings of the encoder it was started with: not another one
        if config.open_vocab_embedder is None:
            LOG.warning("The model's QA head has no record of its embedder; the one of %s is recorded", cehrgpt_args.open_vocab_embeddings_dir)
            config.open_vocab_embedder = assets.embedder
        require_same_embedder(config.open_vocab_embedder, assets.embedder, "the question embeddings of open_vocab_embeddings_dir")
        model.set_question_embeddings(assets.embeddings)
    return assets


def load_and_create_model(
    model_args: ModelArguments,
    cehrgpt_args: CehrGPTArguments,
    tokenizer: CehrGptTokenizer,
) -> CEHRGPT2LMHeadModel:
    attn_implementation = resolve_attn_implementation(
        backbone=cehrgpt_args.backbone,
        requested=cehrgpt_args.force_attn_implementation,
    )
    torch_dtype = get_torch_dtype(model_args.torch_dtype)
    model_abspath = os.path.expanduser(model_args.model_name_or_path)
    if cehrgpt_args.continue_pretrain:
        try:
            pretrained_model = CEHRGPT2LMHeadModel.from_pretrained(
                model_abspath,
                attn_implementation=attn_implementation,
                torch_dtype=torch_dtype,
            )
            if (
                pretrained_model.config.max_position_embeddings
                < model_args.max_position_embeddings
            ):
                LOG.info(
                    f"Increase model.config.max_position_embeddings to {model_args.max_position_embeddings}"
                )
                pretrained_model.config.max_position_embeddings = (
                    model_args.max_position_embeddings
                )
                pretrained_model.resize_position_embeddings(
                    model_args.max_position_embeddings
                )
            return pretrained_model
        except Exception as e:
            LOG.error(
                f"When continue_pretrain is set to True, it assumes that CEHR-GPT has been trained "
                f"and will be used to pretrain on new datasets. The CEHR-GPT checkpoint must exist at {model_abspath}"
            )
            raise e
    pretrained_token_ids, pretrained_embeddings = get_pretrained_embeddings(
        tokenizer, cehrgpt_args
    )
    try:
        model_config = CEHRGPTConfig.from_pretrained(
            model_abspath, attn_implementation=attn_implementation
        )
    except Exception as e:
        LOG.warning(e)
        if cehrgpt_args.causal_sfm:
            model_args.max_position_embeddings += 1
        if len(pretrained_token_ids) > 0:
            pretrained_embedding_dim = pretrained_embeddings.shape[1]
        else:
            pretrained_embedding_dim = model_args.hidden_size

        model_args_cehrgpt = model_args.as_dict()
        model_args_cehrgpt.pop("attn_implementation")
        # CEHR-GPT does not support this anymore
        model_args_cehrgpt.pop("exclude_position_ids")
        model_config = CEHRGPTConfig(
            activation_function=cehrgpt_args.activation_function,
            vocab_size=tokenizer.vocab_size,
            value_vocab_size=tokenizer.value_vocab_size,
            time_token_vocab_size=tokenizer.time_token_vocab_size,
            bos_token_id=tokenizer.end_token_id,
            eos_token_id=tokenizer.end_token_id,
            lab_token_ids=tokenizer.lab_token_ids,
            token_to_time_token_mapping=tokenizer.token_to_time_token_mapping,
            attn_implementation=attn_implementation,
            causal_sfm=cehrgpt_args.causal_sfm,
            demographics_size=cehrgpt_args.demographics_size,
            next_token_prediction_loss_weight=cehrgpt_args.next_token_prediction_loss_weight,
            lab_token_penalty=cehrgpt_args.lab_token_penalty,
            lab_token_loss_weight=cehrgpt_args.lab_token_loss_weight,
            value_prediction_loss_weight=cehrgpt_args.value_prediction_loss_weight,
            entropy_penalty=cehrgpt_args.entropy_penalty,
            entropy_penalty_alpha=cehrgpt_args.entropy_penalty_alpha,
            n_pretrained_embeddings_layers=cehrgpt_args.n_pretrained_embeddings_layers,
            tie_pretrained_embeddings=cehrgpt_args.tie_pretrained_embeddings,
            tie_motor_task_embeddings=cehrgpt_args.tie_motor_task_embeddings,
            use_pretrained_embeddings=len(pretrained_token_ids) > 0,
            pretrained_embedding_dim=pretrained_embedding_dim,
            apply_rotary=cehrgpt_args.apply_rotary,
            sample_packing_max_positions=(
                cehrgpt_args.max_tokens_per_batch
                if cehrgpt_args.sample_packing
                else model_args.max_position_embeddings
            ),
            include_motor_time_to_event=cehrgpt_args.include_motor_time_to_event,
            freeze_cehrgpt_generation_model=cehrgpt_args.freeze_cehrgpt_generation_model,
            include_age_at_vs_prediction=cehrgpt_args.include_age_at_vs_prediction,
            age_at_vs_vocab_size=(
                tokenizer.age_at_vs_vocab_size
                if cehrgpt_args.include_age_at_vs_prediction
                else None
            ),
            age_at_vs_prediction_loss_weight=cehrgpt_args.age_at_vs_prediction_loss_weight,
            include_year_at_vs_prediction=cehrgpt_args.include_year_at_vs_prediction,
            year_at_vs_vocab_size=(
                tokenizer.year_at_vs_vocab_size
                if cehrgpt_args.include_year_at_vs_prediction
                else None
            ),
            year_at_vs_prediction_loss_weight=cehrgpt_args.year_at_vs_prediction_loss_weight,
            motor_tte_vocab_size=tokenizer.motor_tte_vocab_size,
            motor_time_to_event_weight=cehrgpt_args.motor_time_to_event_weight,
            motor_num_time_pieces=cehrgpt_args.motor_num_time_pieces,
            motor_time_bins=tokenizer.get_motor_time_bins(
                cehrgpt_args.motor_num_time_pieces
            ),
            motor_task_prevalence_rates=tokenizer.get_motor_task_prevalence_rates(),
            motor_max_log2_cumulative_hazard=cehrgpt_args.motor_max_log2_cumulative_hazard,
            linear_prob_n_layer=cehrgpt_args.linear_prob_n_layer,
            motor_head_on_decoder=cehrgpt_args.motor_head_on_decoder,
            motor_ancestor_tasks=cehrgpt_args.motor_ancestor_tasks,
            ve_token_id=tokenizer.ve_token_id,
            vs_token_id=tokenizer.vs_token_id,
            att_token_ids=tokenizer.att_token_ids,
            use_local_attention=cehrgpt_args.use_local_attention,
            local_attention_n_prev_visits=cehrgpt_args.local_attention_n_prev_visits,
            use_time_embedding=cehrgpt_args.use_time_embedding,
            n_time_embd=cehrgpt_args.n_time_embd,
            time_embedding_scaling_factor=cehrgpt_args.time_embedding_scaling_factor,
            age_embedding_scaling_factor=cehrgpt_args.age_embedding_scaling_factor,
            linear_prob_token_id=tokenizer.linear_token_id,
            n_inner=cehrgpt_args.inner_dim,
            decoder_mlp=cehrgpt_args.decoder_mlp,
            backbone=cehrgpt_args.backbone,
            rms_norm_eps=cehrgpt_args.rms_norm_eps,
            num_key_value_heads=cehrgpt_args.num_key_value_heads,
            rope_theta=cehrgpt_args.rope_theta,
            use_qk_norm=cehrgpt_args.use_qk_norm,
            resid_pdrop=cehrgpt_args.resid_pdrop,
            embd_pdrop=cehrgpt_args.embd_pdrop,
            attn_pdrop=cehrgpt_args.attn_pdrop,
            **model_args_cehrgpt,
        )

    model = CEHRGPT2LMHeadModel(model_config)
    if pretrained_token_ids:
        model.cehrgpt.update_pretrained_embeddings(
            pretrained_token_ids, pretrained_embeddings
        )
        # which encoder made the vectors, when their folder says so
        model.config.pretrained_embedder = read_embedder(
            cehrgpt_args.pretrained_embedding_path
        )

    LOG.info("Model vocab_size: %s", model.config.vocab_size)
    LOG.info("Model value_vocab_size: %s", getattr(model.config, "value_vocab_size", 0))
    LOG.info("Model time_token_vocab_size: %s", getattr(model.config, "time_token_vocab_size", 0))
    LOG.info("Model motor_tte_vocab_size: %s", getattr(model.config, "motor_tte_vocab_size", 0))
    LOG.info("Model age_at_vs_vocab_size: %s", getattr(model.config, "age_at_vs_vocab_size", 0))
    LOG.info("Model year_at_vs_vocab_size: %s", getattr(model.config, "year_at_vs_vocab_size", 0))
    LOG.info("Model use_time_embedding: %s", getattr(model.config, "use_time_embedding", False))
    if getattr(model.config, "use_time_embedding", False):
        LOG.info("Model n_time_embd: %s", getattr(model.config, "n_time_embd", None))
        LOG.info("Model time_embedding_scaling_factor: %s", getattr(model.config, "time_embedding_scaling_factor", None))
        LOG.info("Model age_embedding_scaling_factor: %s", getattr(model.config, "age_embedding_scaling_factor", None))
    LOG.info("Model use_local_attention: %s", getattr(model.config, "use_local_attention", False))
    if getattr(model.config, "use_local_attention", False):
        LOG.info(
            "Model local_attention_n_prev_visits: %s",
            getattr(model.config, "local_attention_n_prev_visits", None),
        )

    if model.config.torch_dtype == torch.bfloat16:
        return model.bfloat16()
    elif model.config.torch_dtype == torch.float16:
        return model.half()

    return model



def _load_parquet_dataset(
    data_args: DataTrainingArguments,
    cehrgpt_args: CehrGPTArguments,
    training_args,
) -> DatasetDict:
    """Load and split the raw parquet dataset into train/validation/(optional) test splits."""
    exclude_columns = (
        None if cehrgpt_args.keep_unused_parquet_columns else UNUSED_PRETRAINING_COLUMNS
    )
    dataset = load_parquet_as_dataset(
        os.path.expanduser(data_args.data_folder),
        split="train",
        streaming=data_args.streaming,
        exclude_columns=exclude_columns,
    )

    # Streaming: split by count
    if data_args.streaming and data_args.validation_split_num:
        dataset = dataset.shuffle(buffer_size=10_000, seed=training_args.seed)
        return DatasetDict({
            "train": dataset.skip(data_args.validation_split_num),
            "validation": dataset.take(data_args.validation_split_num),
        })

    # Split by explicit patient ID lists
    if cehrgpt_args.patient_splits_path:
        # Take the union of data_folder and test_data_folder so all splits can be
        # filtered uniformly from one combined dataset.
        if data_args.test_data_folder:
            test_dataset = load_parquet_as_dataset(
                os.path.expanduser(data_args.test_data_folder),
                split="train",
                exclude_columns=exclude_columns,
            )
            dataset = datasets.concatenate_datasets([dataset, test_dataset])

        train_patient_ids, val_patient_ids, test_patient_ids = load_patient_splits(
            cehrgpt_args.patient_splits_path, dataset.unique("person_id")
        )
        if not val_patient_ids:
            np.random.seed(seed=training_args.seed)
            np.random.shuffle(train_patient_ids)
            train_end = int(
                len(train_patient_ids) * (1 - data_args.validation_split_percentage)
            )
            train_patient_ids = train_patient_ids[:train_end]
            val_patient_ids = train_patient_ids[train_end:]

        train_set = filter_by_patient_ids(
            dataset=dataset, patient_ids=train_patient_ids, data_args=data_args
        )
        val_set = filter_by_patient_ids(
            dataset=dataset, patient_ids=val_patient_ids, data_args=data_args
        )
        splits = {"train": train_set, "validation": val_set}
        if test_patient_ids:
            test_set = filter_by_patient_ids(
                dataset=dataset, patient_ids=test_patient_ids, data_args=data_args
            )
            if len(test_set) > 0:
                splits["test"] = test_set
        return DatasetDict(splits)

    # Split by percentage
    if data_args.validation_split_percentage:
        split = dataset.train_test_split(
            test_size=data_args.validation_split_percentage, seed=training_args.seed
        )
        splits = {"train": split["train"], "validation": split["test"]}
        if data_args.test_data_folder:
            test_set = load_parquet_as_dataset(
                os.path.expanduser(data_args.test_data_folder),
                split="train",
                exclude_columns=exclude_columns,
            )
            if len(test_set) > 0:
                splits["test"] = test_set
        return DatasetDict(splits)

    raise RuntimeError(
        f"Can not split the data. If streaming is enabled, validation_split_num needs to be "
        f"defined, otherwise validation_split_percentage needs to be provided. "
        f"The current values are:\n"
        f"validation_split_percentage: {data_args.validation_split_percentage}\n"
        f"validation_split_num: {data_args.validation_split_num}\n"
        f"streaming: {data_args.streaming}"
    )


def _load_meds_dataset(
    data_args: DataTrainingArguments,
    cehrgpt_args: CehrGPTArguments,
    training_args,
    cache_file_collector: CacheFileCollector,
) -> DatasetDict:
    """Load (or create and cache) the MEDS-formatted dataset."""
    meds_extension_path = get_meds_extension_path(
        data_folder=data_args.data_folder,
        dataset_prepared_path=data_args.dataset_prepared_path,
    )
    try:
        LOG.info(
            "Trying to load the MEDS extension from disk at %s...", meds_extension_path
        )
        dataset = load_from_disk(meds_extension_path)
        if data_args.streaming:
            if isinstance(dataset, DatasetDict):
                dataset = {
                    k: v.to_iterable_dataset(
                        num_shards=training_args.dataloader_num_workers
                    )
                    for k, v in dataset.items()
                }
            else:
                dataset = dataset.to_iterable_dataset(
                    num_shards=training_args.dataloader_num_workers
                )
    except FileNotFoundError as e:
        LOG.warning(e)
        dataset = create_meds_dataset(
            data_args=data_args,
            rules_file=cehrgpt_args.meds_visit_rules_file,
            dataset_mappings=[
                MedToCehrGPTDatasetMapping(
                    data_args=data_args,
                    include_inpatient_hour_token=cehrgpt_args.include_inpatient_hour_token,
                )
            ],
            cache_file_collector=cache_file_collector,
        )
        if not data_args.streaming:
            dataset.save_to_disk(str(meds_extension_path))
            stats = clean_up_dataset_caches(dataset, cache_file_collector)
            LOG.info(
                "Clean up the cached files for the cehrgpt dataset transformed from the MEDS: %s",
                stats,
            )
            dataset = load_from_disk(str(meds_extension_path))
    return dataset


def main():
    cehrgpt_args, data_args, model_args, training_args = parse_runner_args()
    if cehrgpt_args.sample_packing and data_args.streaming:
        raise RuntimeError(
            f"sample_packing is not supported when streaming is enabled, please set streaming to False"
        )
    if cehrgpt_args.motor_ancestor_tasks and not cehrgpt_args.motor_use_ontology:
        raise RuntimeError("motor_ancestor_tasks requires motor_use_ontology")

    if data_args.streaming:
        # This is for disabling the warning message https://github.com/huggingface/transformers/issues/5486
        # This happens only when streaming is enabled
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        # The iterable dataset doesn't have sharding implemented, so the number of works has to be set to 0
        # Otherwise the trainer will throw an error
        training_args.dataloader_num_workers = 0
        training_args.dataloader_prefetch_factor = None

    processed_dataset: Optional[DatasetDict] = None
    cache_file_collector = CacheFileCollector()

    if cehrgpt_args.tokenized_dataset_name:
        prepared_ds_path = Path(
            os.path.join(
                data_args.dataset_prepared_path, cehrgpt_args.tokenized_dataset_name
            )
        )
        if prepared_ds_path.exists():
            LOG.warning(
                "The dataset name %s already exists under %s",
                cehrgpt_args.tokenized_dataset_name,
                data_args.dataset_prepared_path,
            )
    else:
        prepared_ds_path = generate_prepared_ds_path(data_args, model_args)
        # generate_prepared_ds_path ignores test_data_folder, so without this a cached
        # dataset prepared without a test split would be silently reused.
        if data_args.test_data_folder:
            test_folder_hash = hashlib.md5(
                os.path.expanduser(data_args.test_data_folder).encode()
            ).hexdigest()[:8]
            prepared_ds_path = prepared_ds_path.with_name(
                f"{prepared_ds_path.name}_test{test_folder_hash}"
            )

    # Determine if an already-tokenized dataset exists and where it lives
    if os.path.exists(os.path.join(data_args.data_folder, "dataset_dict.json")):
        already_tokenized_path = data_args.data_folder
    elif any(prepared_ds_path.glob("*")):
        already_tokenized_path = str(prepared_ds_path)
    else:
        already_tokenized_path = None

    if already_tokenized_path is not None:
        LOG.info("Loading prepared dataset from disk at %s...", already_tokenized_path)
        processed_dataset = load_from_disk(already_tokenized_path)
        tokenizer_name_or_path = os.path.expanduser(
            training_args.output_dir
            if cehrgpt_args.expand_tokenizer
            else model_args.tokenizer_name_or_path
        )
        if not tokenizer_exists(tokenizer_name_or_path):
            raise RuntimeError(
                f"The dataset has been tokenized but the corresponding tokenizer: "
                f"{model_args.tokenizer_name_or_path} does not exist"
            )
        cehrgpt_tokenizer = CehrGptTokenizer.from_pretrained(tokenizer_name_or_path)
    else:
        # Only run tokenization and data transformation in the main process in torch distributed training
        # otherwise the multiple processes will create tokenizers at the same time
        if is_main_process(training_args.local_rank):
            if data_args.is_data_in_meds:
                dataset = _load_meds_dataset(
                    data_args, cehrgpt_args, training_args, cache_file_collector
                )
            else:
                dataset = _load_parquet_dataset(data_args, cehrgpt_args, training_args)

            cehrgpt_tokenizer = load_and_create_tokenizer(
                data_args=data_args,
                model_args=model_args,
                cehrgpt_args=cehrgpt_args,
                dataset=dataset,
            )

            # Retrain the tokenizer in case we want to pretrain the model further using different datasets
            if cehrgpt_args.expand_tokenizer:
                new_tokenizer_path = os.path.expanduser(training_args.output_dir)
                try:
                    cehrgpt_tokenizer = CehrGptTokenizer.from_pretrained(
                        new_tokenizer_path
                    )
                except Exception:
                    cehrgpt_tokenizer = CehrGptTokenizer.expand_trained_tokenizer(
                        cehrgpt_tokenizer=cehrgpt_tokenizer,
                        dataset=dataset["train"],
                        data_args=data_args,
                        # the names of the new tokens, to embed them
                        concept_name_mapping=(
                            load_concept_names_and_ontology(data_args, cehrgpt_args, dataset)[0]
                            if cehrgpt_args.concept_name_encoder
                            else {}
                        ),
                        apply_entropy_filter=cehrgpt_args.apply_entropy_filter,
                        min_patient_count=cehrgpt_args.min_patient_count,
                    )
                    cehrgpt_tokenizer.save_pretrained(
                        os.path.expanduser(training_args.output_dir)
                    )

            # TODO: temp solution, this column is mixed typed and causes an issue when transforming the data
            if not data_args.streaming:
                all_columns = dataset["train"].column_names
                if "visit_concept_ids" in all_columns:
                    dataset = dataset.remove_columns(["visit_concept_ids"])

            # Sort the patient features chronologically and tokenize the data
            processed_dataset = create_cehrgpt_pretraining_dataset(
                dataset=dataset,
                cehrgpt_tokenizer=cehrgpt_tokenizer,
                data_args=data_args,
                cache_file_collector=cache_file_collector,
            )
            # Only save the data to disk if it is not streaming
            if not data_args.streaming:
                processed_dataset.save_to_disk(str(prepared_ds_path))
                stats = clean_up_dataset_caches(processed_dataset, cache_file_collector)
                LOG.info(
                    "Clean up the cached files for the cehrgpt pretraining dataset: %s",
                    stats,
                )
            else:
                cache_file_collector.remove_cache_files()

        # After main-process-only operations, synchronize all processes to ensure consistency
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        # Loading tokenizer in all processes in torch distributed training
        tokenizer_name_or_path = os.path.expanduser(
            training_args.output_dir
            if cehrgpt_args.expand_tokenizer
            else model_args.tokenizer_name_or_path
        )
        cehrgpt_tokenizer = CehrGptTokenizer.from_pretrained(tokenizer_name_or_path)
        # Load the dataset from disk again to in torch distributed training
        if not data_args.streaming:
            processed_dataset = load_from_disk(str(prepared_ds_path))

    if processed_dataset is None:
        raise RuntimeError("The processed dataset cannot be None")

    if data_args.test_data_folder and "test" not in processed_dataset:
        LOG.warning(
            "test_data_folder is set but the loaded processed dataset has no 'test' split "
            "(it was prepared without one); test_data_folder is ignored."
        )

    def filter_func(examples):
        if cehrgpt_args.drop_long_sequences:
            return [
                model_args.max_position_embeddings >= _ >= data_args.min_num_tokens
                for _ in examples["num_of_concepts"]
            ]
        else:
            return [_ >= data_args.min_num_tokens for _ in examples["num_of_concepts"]]

    # Create the args for batched filtering
    filter_args = {"batched": True, "batch_size": data_args.preprocessing_batch_size}
    # If the dataset is not in a streaming mode, we could add num_proc to enable parallelization
    if not data_args.streaming:
        filter_args["num_proc"] = data_args.preprocessing_num_workers

    # The filter can't be applied to a DatasetDict of IterableDataset (in case of streaming)
    # we need to iterate through all the datasets and apply the filter separately
    if isinstance(processed_dataset, DatasetDict) or isinstance(
        processed_dataset, IterableDatasetDict
    ):
        for key in processed_dataset.keys():
            processed_dataset[key] = processed_dataset[key].filter(
                filter_func, **filter_args
            )
    else:
        processed_dataset = processed_dataset.filter(filter_func, **filter_args)

    # Add [VS] / [VE] tokens if the tokenizer was trained without them (e.g. ablation tokenizers).
    if cehrgpt_tokenizer.ensure_visit_tokens():
        tokenizer_save_path = os.path.expanduser(training_args.output_dir)
        LOG.warning(
            "[VS]/[VE] tokens were missing and have been added. "
            "Saving updated tokenizer to %s",
            tokenizer_save_path,
        )
        cehrgpt_tokenizer.save_pretrained(tokenizer_save_path)

    if cehrgpt_args.include_motor_time_to_event:
        cehrgpt_tokenizer.set_motor_ancestor_tasks(cehrgpt_args.motor_ancestor_tasks)

    if cehrgpt_args.concept_name_encoder:
        embedding_path = os.path.expanduser(cehrgpt_args.pretrained_embedding_path)
        if is_main_process(training_args.local_rank):
            # imported here: only this step needs sentence-transformers
            from cehrgpt.models.concept_name_encoder import embed_concept_names

            embed_concept_names(
                cehrgpt_tokenizer.concept_name_mapping,
                cehrgpt_args.concept_name_encoder,
                embedding_path,
            )
            shutil.copy(
                os.path.join(embedding_path, PRETRAINED_EMBEDDING_EMBEDDER_FILE_NAME),
                tokenizer_name_or_path,
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        cehrgpt_tokenizer.concept_name_encoder = read_embedder(embedding_path)

    model = load_and_create_model(model_args, cehrgpt_args, cehrgpt_tokenizer)
    open_vocab_assets = setup_open_vocab(
        model,
        cehrgpt_args,
        cehrgpt_tokenizer,
        os.path.expanduser(
            training_args.output_dir
            if cehrgpt_args.expand_tokenizer
            else model_args.tokenizer_name_or_path
        ),
    )

    # Try to update motor tte vocab size if the new configuration is different from the existing one
    if cehrgpt_args.include_motor_time_to_event:
        # Backward compatibility
        if getattr(model.config, "linear_prob_token_id", None) is None:
            setattr(
                model.config, "linear_prob_token_id", cehrgpt_tokenizer.linear_token_id
            )
        # A MOTOR head built below (new, or a new vocab size) follows the flags;
        # a loaded head's weights fix where it sits and its number of linear prob layers
        motor_tte_vocab_size = cehrgpt_tokenizer.motor_tte_vocab_size
        if motor_tte_vocab_size and (
            model.motor_tte is None
            or model.config.motor_tte_vocab_size != motor_tte_vocab_size
        ):
            model.config.motor_head_on_decoder = cehrgpt_args.motor_head_on_decoder
            model.config.linear_prob_n_layer = cehrgpt_args.linear_prob_n_layer
        else:
            for name in ("motor_head_on_decoder", "linear_prob_n_layer", "tie_motor_task_embeddings"):
                requested, loaded = getattr(cehrgpt_args, name), getattr(model.config, name)
                if requested != loaded:
                    LOG.warning(
                        "%s=%s was requested but the loaded model has %s; "
                        "keeping the loaded model's setting",
                        name,
                        requested,
                        loaded,
                    )
        if getattr(model.config, "motor_time_bins", None) is None:
            setattr(
                model.config,
                "motor_time_bins",
                cehrgpt_tokenizer.get_motor_time_bins(
                    model.config.motor_num_time_pieces
                ),
            )
        if (
            getattr(model.config, "motor_time_to_event_weight", None)
            != cehrgpt_args.motor_time_to_event_weight
        ):
            setattr(
                model.config,
                "motor_time_to_event_weight",
                cehrgpt_args.motor_time_to_event_weight,
            )
        model.update_motor_tte_vocab_size(cehrgpt_tokenizer.motor_tte_vocab_size)
        # A new tied head gets the vectors of its tasks; a loaded one carries them
        if model.config.tie_motor_task_embeddings and not model.motor_tte.task_is_pretrained.any():
            task_ids, vectors = get_pretrained_motor_task_embeddings(cehrgpt_tokenizer, cehrgpt_args)
            model.motor_tte.set_pretrained_task_embeddings(task_ids, vectors)
            LOG.info("%s of the %s MOTOR tasks have a tied weight", len(task_ids), model.config.motor_tte_vocab_size)

        if cehrgpt_args.freeze_cehrgpt_generation_model:
            for param in model.cehrgpt.parameters():
                param.requires_grad = False
            # Calculate the total number of trainable parameters
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            LOG.info(
                "Freeze the cehrgpt generation model weights. Total number of trainable parameters: %s",
                trainable_params,
            )

    # Expand tokenizer to adapt to the new pretraining dataset
    if model.config.vocab_size < cehrgpt_tokenizer.vocab_size:
        model.resize_token_embeddings(cehrgpt_tokenizer.vocab_size)
        # Update the pretrained embedding weights if they are available
        pretrained_token_ids, pretrained_embeddings = get_pretrained_embeddings(
            cehrgpt_tokenizer, cehrgpt_args
        )
        if model.config.use_pretrained_embeddings:
            model.cehrgpt.update_pretrained_embeddings(
                pretrained_token_ids, pretrained_embeddings
            )
        elif pretrained_token_ids:
            model.config.pretrained_embedding_dim = pretrained_embeddings.shape[1]
            model.config.use_pretrained_embeddings = True
            model.cehrgpt.initialize_pretrained_embeddings()
            model.cehrgpt.update_pretrained_embeddings(
                pretrained_token_ids, pretrained_embeddings
            )

    if model.config.include_values and model.config.value_vocab_size < cehrgpt_tokenizer.value_vocab_size:
        model.resize_value_embeddings(cehrgpt_tokenizer.value_vocab_size)

    # Detecting last checkpoint.
    last_checkpoint = get_last_hf_checkpoint(training_args)

    # Set seed before initializing model.
    set_seed(training_args.seed)

    if not data_args.streaming and not cehrgpt_args.sample_packing:
        processed_dataset.set_format("pt")

    callbacks = []
    if cehrgpt_args.use_early_stopping:
        callbacks.append(
            CustomEarlyStoppingCallback(
                model_args.early_stopping_patience,
                cehrgpt_args.early_stopping_threshold,
            )
        )
    if cehrgpt_args.instability_probe:
        callbacks.append(
            InstabilityProbe(every=cehrgpt_args.instability_probe_every)
        )
    if cehrgpt_args.stop_at_step > 0:
        callbacks.append(StopAtStepCallback(cehrgpt_args.stop_at_step))
    if cehrgpt_args.profile_gpu_steps > 0:
        callbacks.append(
            GpuProfileCallback(
                num_steps=cehrgpt_args.profile_gpu_steps,
                start_step=cehrgpt_args.profile_gpu_start_step,
            )
        )

    if cehrgpt_args.sample_packing:
        trainer_class = partial(
            SamplePackingTrainer,
            max_tokens_per_batch=cehrgpt_args.max_tokens_per_batch,
            max_position_embeddings=model_args.max_position_embeddings,
            train_lengths=processed_dataset["train"]["num_of_concepts"],
            validation_lengths=(
                processed_dataset["validation"]
                if "validation" in processed_dataset
                else processed_dataset["test"]
            )["num_of_concepts"],
            aux_loss_warmup_steps=cehrgpt_args.aux_loss_warmup_steps,
            aux_loss_start_step=cehrgpt_args.aux_loss_start_step,
            open_vocab_start_step=cehrgpt_args.open_vocab_start_step,
        )
        training_args.per_device_train_batch_size = 1
        training_args.per_device_eval_batch_size = 1
        data_collator_fn = partial(
            SamplePackingCehrGptDataCollator,
            cehrgpt_args.max_tokens_per_batch,
            model_args.max_position_embeddings,
        )
    else:
        trainer_class = partial(
            CehrGptTrainer,
            aux_loss_warmup_steps=cehrgpt_args.aux_loss_warmup_steps,
            aux_loss_start_step=cehrgpt_args.aux_loss_start_step,
            open_vocab_start_step=cehrgpt_args.open_vocab_start_step,
        )
        data_collator_fn = CehrGptDataCollator

    trainer = trainer_class(
        model=model,
        data_collator=data_collator_fn(
            tokenizer=cehrgpt_tokenizer,
            max_length=(
                cehrgpt_args.max_tokens_per_batch
                if cehrgpt_args.sample_packing
                else model_args.max_position_embeddings
            ),
            shuffle_records=data_args.shuffle_records,
            include_ttv_prediction=model_args.include_ttv_prediction,
            use_sub_time_tokenization=model_args.use_sub_time_tokenization,
            include_values=model_args.include_values,
            include_motor_time_to_event=cehrgpt_args.include_motor_time_to_event,
            motor_sampling_probability=cehrgpt_args.motor_sampling_probability,
            is_data_in_meds=data_args.is_data_in_meds,
            include_age_at_vs_prediction=cehrgpt_args.include_age_at_vs_prediction,
            include_year_at_vs_prediction=cehrgpt_args.include_year_at_vs_prediction,
            open_vocab_assets=open_vocab_assets,
            open_vocab_num_questions=cehrgpt_args.open_vocab_num_questions,
            open_vocab_positive_fraction=cehrgpt_args.open_vocab_positive_fraction,
            open_vocab_hard_negative_fraction=cehrgpt_args.open_vocab_hard_negative_fraction,
            open_vocab_count_power=cehrgpt_args.open_vocab_count_power,
        ),
        train_dataset=processed_dataset["train"],
        eval_dataset=(
            processed_dataset["validation"]
            if "validation" in processed_dataset
            else processed_dataset["test"]
        ),
        args=training_args,
        callbacks=callbacks,
    )

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model()  # Saves the tokenizer too for easy upload
    metrics = train_result.metrics

    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()


if __name__ == "__main__":
    main()
