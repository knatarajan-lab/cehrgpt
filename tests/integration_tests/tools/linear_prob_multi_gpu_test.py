import glob
import json
import os
import pickle
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

os.environ["WANDB_MODE"] = "disabled"
os.environ["USE_TF"] = "0"

from datasets import DatasetDict, load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cehrgpt.models.pretrained_embeddings import (
    PRETRAINED_EMBEDDING_CONCEPT_FILE_NAME,
    PRETRAINED_EMBEDDING_VECTOR_FILE_NAME,
)
from cehrgpt.runners.hf_cehrgpt_pretrain_runner import main as train_main
from cehrgpt.explainability import cohort_runner
from cehrgpt.explainability import compute_attention_rollout as rollout
from cehrgpt.explainability import compute_gradient_attribution as gradient
from cehrgpt.tools.linear_prob import compute_cehrgpt_features as cf
from cehrgpt.tools.linear_prob.feature_io import read_feature_info


class LinearProbMultiWorkerIntegrationTest(unittest.TestCase):
    """
    Real model, real worker subprocesses: the features extracted by two sharded workers must
    equal the features extracted by a single worker over the whole dataset.
    """

    @classmethod
    def setUpClass(cls):
        root = Path(os.path.abspath(__file__)).parent.parent.parent.parent
        data_folder = os.path.join(root, "sample_data", "pretrain")
        embeddings = os.path.join(root, "sample_data", "pretrained_embeddings")
        vocab_dir = os.path.join(root, "sample_data", "omop_vocab")
        cls.temp_dir = tempfile.mkdtemp()
        cls.model_folder = os.path.join(cls.temp_dir, "model")
        prepared = os.path.join(cls.temp_dir, "prepared")
        test_folder = os.path.join(cls.temp_dir, "test_data")
        for folder in (cls.model_folder, prepared, test_folder):
            Path(folder).mkdir()
        for name in (
            PRETRAINED_EMBEDDING_CONCEPT_FILE_NAME,
            PRETRAINED_EMBEDDING_VECTOR_FILE_NAME,
        ):
            shutil.copy(os.path.join(embeddings, name), cls.model_folder)
        sequences = pd.read_parquet(os.path.join(data_folder, "patient_sequence.parquet"))
        sequences.head(20).to_parquet(os.path.join(test_folder, "patient_sequence.parquet"))

        # 1. a tiny pretrained model, tokenizer and tokenized dataset
        sys.argv = [
            "pretrain",
            "--model_name_or_path", cls.model_folder,
            "--tokenizer_name_or_path", cls.model_folder,
            "--output_dir", cls.model_folder,
            "--data_folder", data_folder,
            "--test_data_folder", test_folder,
            "--dataset_prepared_path", prepared,
            "--pretrained_embedding_path", cls.model_folder,
            "--vocab_dir", vocab_dir,
            "--max_steps", "2",
            "--save_steps", "2",
            "--save_strategy", "steps",
            "--hidden_size", "96",
            "--max_position_embeddings", "128",
            "--validation_split_percentage", "0.1",
            "--use_early_stopping", "false",
            "--report_to", "none",
            "--exclude_position_ids", "true",
            "--apply_rotary", "true",
        ]
        train_main()
        tokenized = load_from_disk(
            [p for p in glob.glob(os.path.join(prepared, "*")) if os.path.exists(os.path.join(p, "dataset_dict.json"))][0]
        )

        # 2. turn it into a linear-probe cohort dataset (labels and prediction times added)
        def add_cohort_columns(batch, indices):
            return {
                "age_at_index": [50.0 + i % 30 for i in indices],
                "classifier_label": [i % 2 for i in indices],
                "index_date": [1.6e9 + 86400.0 * i for i in indices],
            }

        cls.processed = DatasetDict(
            {
                split: tokenized[split].map(add_cohort_columns, batched=True, with_indices=True)
                for split in ("train", "validation", "test")
            }
        )
        persons = sorted(
            {i for split in cls.processed.values() for i in split["person_id"]}
        )
        cohort_folder = os.path.join(cls.temp_dir, "cohort")
        Path(cohort_folder).mkdir()
        pd.DataFrame(
            {
                "person_id": persons,
                "index_date": pd.Timestamp("2020-01-01"),
                "gender_concept_id": [8507 if i % 2 else 8532 for i in persons],
                "race_concept_id": [8527] * len(persons),
            }
        ).to_parquet(os.path.join(cohort_folder, "cohort.parquet"))
        cls.persons = persons
        cls.base_argv = [
            "compute_cehrgpt_features",
            "--model_name_or_path", cls.model_folder,
            "--tokenizer_name_or_path", cls.model_folder,
            "--data_folder", cohort_folder,
            "--test_data_folder", cohort_folder,
            "--dataset_prepared_path", os.path.join(cls.temp_dir, "lp_prepared"),
            "--max_position_embeddings", "128",
            "--torch_dtype", "float32",
            "--per_device_eval_batch_size", "1",
            "--preprocessing_num_workers", "1",
            "--report_to", "none",
        ]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir)

    def _read_features(self, output_dir):
        frames = [
            pd.read_parquet(f)
            for f in glob.glob(os.path.join(output_dir, "features_with_label", "*_features", "*.parquet"))
        ]
        frame = pd.concat(frames, ignore_index=True)
        return frame.sort_values(["subject_id", "prediction_time_posix"]).reset_index(drop=True)

    def _run_single_worker(self, output_dir):
        shard = os.path.join(self.temp_dir, "whole_dataset_" + os.path.basename(output_dir))
        DatasetDict(
            {
                "train": cf.concatenate_datasets([self.processed["train"], self.processed["validation"]]),
                "test": self.processed["test"],
            }
        ).save_to_disk(shard)
        with mock.patch.object(
            sys, "argv", self.base_argv + ["--output_dir", output_dir, "--shard_dataset_path", shard]
        ):
            cf.main()

    def test_two_workers_match_a_single_worker(self):
        single_dir = os.path.join(self.temp_dir, "single")
        sharded_dir = os.path.join(self.temp_dir, "sharded")
        self._run_single_worker(single_dir)

        # the workers take their shards out of the saved dataset by row index
        saved = os.path.join(self.temp_dir, "processed_for_shards")
        self.processed.save_to_disk(saved)
        argv = self.base_argv + ["--output_dir", sharded_dir, "--gpu_ids", "0,1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            cf,
            "_load_or_create_prepared_dataset",
            lambda *a, **k: (load_from_disk(saved), None, self.model_folder, saved),
        ):
            code = cf.run_on_multiple_gpus(
                cf.parse_runner_args()[0],
                cf.parse_runner_args()[1],
                cf.parse_runner_args()[2],
                cf.parse_runner_args()[3],
                cuda_devices=["0", "1"],
            )
        self.assertEqual(code, 0, "see worker logs in " + sharded_dir)

        single = self._read_features(single_dir)
        sharded = self._read_features(sharded_dir)
        self.assertEqual(len(sharded), len(single))
        self.assertGreater(len(single), 0)
        for column in ("subject_id", "prediction_time_posix", "boolean_value", "age_at_index", "gender_concept_id", "race_concept_id"):
            np.testing.assert_array_equal(sharded[column].to_numpy(), single[column].to_numpy(), err_msg=column)
        np.testing.assert_allclose(
            np.stack(sharded["features"].to_numpy()),
            np.stack(single["features"].to_numpy()),
            atol=1e-4,
        )
        # the demographics lookup really resolves the ids (they used to be 0)
        self.assertEqual(set(single["race_concept_id"]), {8527})
        self.assertTrue(set(single["gender_concept_id"]).issubset({8507, 8532}))
        self.assertNotIn(0, set(single["gender_concept_id"]))
        # the layout of the vectors is saved with them, by the single worker and by the sharded workers alike
        vectors = np.stack(single["features"].to_numpy())
        for output_dir in (single_dir, sharded_dir):
            info = read_feature_info(Path(output_dir))
            self.assertEqual(info["layout"], ["global", "local"], output_dir)
            self.assertEqual(info["num_features"], vectors.shape[1], output_dir)
            self.assertEqual(2 * info["hidden_size"], vectors.shape[1], output_dir)
            self.assertEqual(sorted(p.name for p in Path(output_dir).glob("feature_info*")), ["feature_info.json"])
        # a model without a MOTOR head has no linear probe state: its global features are its local features
        halves = np.split(vectors, 2, axis=1)
        self.assertEqual(
            read_feature_info(Path(single_dir))["global_is_last_hidden_state"],
            bool(np.allclose(halves[0], halves[1], atol=1e-6)),
        )
        # both workers produced files and the shard folder was cleaned up
        self.assertEqual(len(glob.glob(os.path.join(sharded_dir, "worker_logs", "*.log"))), 2)
        self.assertFalse(os.path.exists(os.path.join(sharded_dir, "temp", "shards")))

    def test_rollout_of_a_cohort(self):
        output_dir = os.path.join(self.temp_dir, "rollout")
        argv = self.base_argv + [
            "--output_dir", output_dir,
            # Below the 128 of the model: a patient is cut at the context window of the model
            "--max_position_embeddings", "64",
            "--explain_max_samples", "6",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            cohort_runner,
            "_load_or_create_prepared_dataset",
            lambda *a, **k: (self.processed, a[-1], self.model_folder, None),
        ):
            # The second run finds every sample saved and adds none
            for _ in range(2):
                rollout.main()

        folder = Path(output_dir) / "attention_rollout_global"
        info = json.loads((folder / "attention_rollout_info.json").read_text())
        self.assertEqual(info["target"], "global")
        self.assertEqual(info["num_samples"], {"train": 6, "test": 6})
        lengths = {
            (person, date): length
            for split in self.processed.values()
            for person, date, length in zip(
                split["person_id"], split["index_date"], split["num_of_concepts"]
            )
        }
        num_tokens = []
        for split in ("train", "test"):
            frame = pd.concat(
                [pd.read_parquet(f) for f in glob.glob(str(folder / split / "*.parquet"))],
                ignore_index=True,
            )
            self.assertEqual(len(frame), 6)
            for row in frame.itertuples():
                self.assertEqual(len(row.concept_ids), len(row.importance))
                self.assertEqual(len(row.concept_ids), len(row.baseline_importance))
                # The tokens the model was given for the patient and no padding: the data
                # processor cuts a history to the context window and can drop its last token
                length = lengths[(row.subject_id, row.prediction_time_posix)]
                self.assertLessEqual(len(row.concept_ids), min(length, 128))
                self.assertGreaterEqual(len(row.concept_ids), min(length, 128) - 2)
                self.assertTrue((np.asarray(row.importance) >= 0).all())
                np.testing.assert_allclose(np.sum(row.importance), 1.0, rtol=1e-4)
                np.testing.assert_allclose(np.sum(row.baseline_importance), 1.0, rtol=1e-4)
                num_tokens.append(len(row.concept_ids))
            concepts = pd.read_csv(folder / f"{split}_concept_importance.csv")
            np.testing.assert_allclose(concepts["mean_importance"].sum(), 1.0, rtol=1e-4)
            self.assertTrue((concepts["num_samples"] <= 6).all())
            self.assertFalse(concepts["concept_id"].astype(str).str.fullmatch(r"\d{1,3}").all())
        # A patient longer than --max_position_embeddings is not cut there
        self.assertGreater(max(num_tokens), 64)

    def test_gradient_attribution_is_the_same_with_sample_packing(self):
        # A probe of random weights: the attributions only have to agree between the two runs.
        # The eager attention of the test model takes no row longer than its 128 positions
        probe_dir = Path(self.temp_dir) / "probe"
        probe_dir.mkdir()
        features, labels = np.random.default_rng(0).normal(size=(40, 96)), np.arange(40) % 2
        scaler = StandardScaler().fit(features)
        with open(probe_dir / "feature_processor.pickle", "wb") as f:
            pickle.dump({"feature_scaler": scaler}, f)
        with open(probe_dir / "model.pickle", "wb") as f:
            pickle.dump(LogisticRegression().fit(scaler.transform(features), labels), f)

        samples = {}
        for name, packing in (("one_a_row", []), ("packed", ["--sample_packing", "--max_tokens_per_batch", "128"])):
            output_dir = os.path.join(self.temp_dir, "gradient_" + name)
            argv = self.base_argv + ["--output_dir", output_dir, "--gradient_attribution_probe_dir", str(probe_dir)]
            with mock.patch.object(sys, "argv", argv + packing), mock.patch.object(
                cohort_runner,
                "_load_or_create_prepared_dataset",
                lambda *a, **k: (self.processed, a[-1], self.model_folder, None),
            ):
                gradient.main()
            files = glob.glob(os.path.join(output_dir, "gradient_attribution_global", "*", "*.parquet"))
            samples[name] = (
                pd.concat([pd.read_parquet(f) for f in files])
                .sort_values(["subject_id", "prediction_time_posix"])
                .reset_index(drop=True)
            )
        # Several patients were in a row of the packed run
        self.assertLess(len(files), len(samples["packed"]))
        self.assertEqual(len(samples["packed"]), len(samples["one_a_row"]))
        for column in ("attribution", "importance", "baseline_importance", "concept_ids"):
            for packed, one_a_row in zip(samples["packed"][column], samples["one_a_row"][column]):
                if column == "concept_ids":
                    self.assertEqual(list(packed), list(one_a_row))
                else:
                    np.testing.assert_allclose(packed, one_a_row, atol=1e-4, err_msg=column)
        np.testing.assert_allclose(
            samples["packed"]["predicted_boolean_probability"],
            samples["one_a_row"]["predicted_boolean_probability"],
            atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
