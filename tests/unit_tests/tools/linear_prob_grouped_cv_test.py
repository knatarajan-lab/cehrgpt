import argparse
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from cehrgpt.tools.linear_prob import train_with_cehrgpt_features as train
from cehrgpt.tools.linear_prob.feature_io import write_feature_info
from cehrgpt.tools.zero_shot_motor_predictions import cv_log_loss, cv_roc_auc

from .linear_prob_feature_sets_test import HIDDEN, make_args, metrics_of, write_split


class CvFoldsTest(unittest.TestCase):
    def test_the_earlier_folds_can_be_asked_for(self):
        args = argparse.Namespace(seed=42, disable_group_cv_by_subject=True)
        self.assertEqual(train.cv_folds(np.zeros(10), np.arange(10), args), train.DEFAULT_CV_FOLDS)

    def test_grouped_folds_never_split_a_subject(self):
        rng = np.random.default_rng(0)
        subjects = rng.integers(0, 60, 600)
        labels = rng.integers(0, 2, 600)
        args = argparse.Namespace(seed=42, cv_folds=5)  # grouped by default
        folds = train.cv_folds(labels, subjects, args)
        self.assertEqual(len(folds), 5)
        for fit, held_out in folds:
            self.assertFalse(set(subjects[fit]) & set(subjects[held_out]))
        all_held_out = np.concatenate([held_out for _, held_out in folds])
        self.assertEqual(sorted(all_held_out), list(range(600)))


class BlockwiseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def combined(self, informative: slice):
        write_split(self.root, "train", 400, 0, 2 * HIDDEN, informative)
        write_split(self.root, "test", 300, 1, 2 * HIDDEN, informative)
        write_feature_info(self.root, 2 * HIDDEN, combined=True, global_is_last_hidden_state=False)

    def test_the_metrics_tell_how_c_was_picked(self):
        self.combined(informative=slice(0, HIDDEN))
        train.main(make_args(self.root, feature_sets=["global"]))
        metrics = metrics_of(self.root, "logistic_global")
        self.assertEqual(metrics["cv"], "grouped by subject")
        self.assertGreater(metrics["cv_roc_auc"], 0.9)
        self.assertGreater(metrics["C"], 0)

    def test_the_metrics_tell_when_the_earlier_folds_were_used(self):
        self.combined(informative=slice(0, HIDDEN))
        train.main(make_args(self.root, feature_sets=["global"], disable_group_cv_by_subject=True))
        self.assertEqual(metrics_of(self.root, "logistic_global")["cv"], "stratified")

    def test_the_blockwise_model_keeps_the_scale_with_the_best_cv(self):
        self.combined(informative=slice(0, HIDDEN))
        scales = [0.0, 0.5, 1.0]
        train.main(make_args(self.root, feature_sets=["global"], local_block_scales=scales))
        metrics = metrics_of(self.root, "logistic_blockwise")
        self.assertIn(metrics["local_scale"], scales)
        by_scale = metrics["cv_roc_auc_by_scales"]
        self.assertEqual(sorted(by_scale), sorted(f"local {s}" for s in scales))
        self.assertAlmostEqual(by_scale[f"local {metrics['local_scale']}"], max(by_scale.values()))
        self.assertAlmostEqual(metrics["cv_roc_auc"], max(by_scale.values()))
        self.assertGreater(metrics["roc_auc"], 0.9)
        with open(self.root / "logistic_blockwise" / "model.pickle", "rb") as f:
            model = pickle.load(f)
        self.assertEqual(model.coef_.shape[1], 2 * HIDDEN)
        self.assertEqual(model.block_scales_, {"local": metrics["local_scale"]})
        self.assertTrue((self.root / "logistic_blockwise" / "feature_processor.pickle").exists())

    def test_a_scale_of_zero_is_the_global_features_alone(self):
        self.combined(informative=slice(0, HIDDEN))
        train.main(make_args(self.root, feature_sets=["global"], local_block_scales=[0.0]))
        with open(self.root / "logistic_blockwise" / "model.pickle", "rb") as f:
            model = pickle.load(f)
        np.testing.assert_allclose(model.coef_[0, HIDDEN:], 0.0)
        self.assertAlmostEqual(
            metrics_of(self.root, "logistic_blockwise")["roc_auc"],
            metrics_of(self.root, "logistic_global")["roc_auc"],
            places=6,
        )

    def test_the_task_features_keep_their_weight_and_the_others_are_scaled(self):
        # [global | task | local], and only the task features tell the label
        task = slice(HIDDEN, 2 * HIDDEN)
        write_split(self.root, "train", 400, 0, 3 * HIDDEN, task)
        write_split(self.root, "test", 300, 1, 3 * HIDDEN, task)
        write_feature_info(self.root, 3 * HIDDEN, True, False, motor_tasks=["1"], task_size=HIDDEN)
        train.main(make_args(self.root, feature_sets=["task"], local_block_scales=[0.0]))
        with open(self.root / "logistic_blockwise" / "model.pickle", "rb") as f:
            model = pickle.load(f)
        self.assertEqual(model.block_scales_, {"global": 0.0, "local": 0.0})
        self.assertTrue(np.all(model.coef_[0, task] != 0))
        np.testing.assert_allclose(np.delete(model.coef_[0], task), 0.0)
        metrics = metrics_of(self.root, "logistic_blockwise")
        self.assertGreater(metrics["roc_auc"], 0.9)
        self.assertAlmostEqual(metrics["roc_auc"], metrics_of(self.root, "logistic_task")["roc_auc"], places=6)

    def test_the_validation_patients_of_pretraining_replace_the_folds(self):
        self.combined(informative=slice(0, 1))
        held_out = np.arange(0, 400, 5)  # subject i is row i; 9999 is not in the cohort
        DatasetDict(
            train=Dataset.from_dict({"person_id": np.setdiff1d(np.arange(400), held_out)}),
            validation=Dataset.from_dict({"person_id": [*held_out, 9999]}),
        ).save_to_disk(str(self.root / "tokenized"))
        path = str(self.root / "tokenized")
        train.main(make_args(self.root, feature_sets=["concatenated"], validation_dataset_path=path))
        metrics = metrics_of(self.root, "logistic")
        # by hand: fit without the validation patients, score them
        frame = pd.read_parquet(self.root / "features_with_label" / "train_features")
        x, y = StandardScaler().fit_transform(np.stack(frame["features"])), frame["boolean_value"].to_numpy()
        fit = np.setdiff1d(np.arange(400), held_out)
        model = LogisticRegression(C=metrics["C"], max_iter=1000).fit(x[fit], y[fit])
        self.assertAlmostEqual(
            metrics["cv_roc_auc"], roc_auc_score(y[held_out], model.decision_function(x[held_out])), places=3
        )
        self.assertEqual(metrics["validation"]["num_samples"], 80)
        self.assertEqual(metrics["validation"]["num_positives"], y[held_out].sum())
        low, high = metrics["validation"]["roc_auc_95_ci"]
        self.assertTrue(low < metrics["cv_roc_auc"] < high)
        # the zero-shot tool scores the same patients
        actual = cv_roc_auc(y, x[:, 0], np.arange(400), train.read_validation_ids(path))
        self.assertAlmostEqual(actual, roc_auc_score(y[held_out], x[held_out, 0]))

    def test_the_log_loss_is_that_of_the_folds_held_out(self):
        self.combined(informative=slice(0, 1))
        train.main(make_args(self.root, feature_sets=["global"], local_block_scales=[0.5]))
        metrics = metrics_of(self.root, "logistic_blockwise")
        frame = pd.read_parquet(self.root / "features_with_label" / "train_features")
        x, y = StandardScaler().fit_transform(np.stack(frame["features"])), frame["boolean_value"].to_numpy()
        zero_shot = np.exp(x[:, 0] - 5) / (1 + np.exp(x[:, 0] - 5))  # ranks well, far too low
        x[:, HIDDEN:] *= 0.5
        probe, raw, recalibrated = [], [], []
        for fit, held_out in train.cv_folds(y, np.arange(400), argparse.Namespace()):
            model = LogisticRegression(C=metrics["C"], max_iter=1000).fit(x[fit], y[fit])
            probe.append(log_loss(y[held_out], model.predict_proba(x[held_out])[:, 1]))
            raw.append(log_loss(y[held_out], zero_shot[held_out]))
            model = LogisticRegression(C=1e9).fit(x[fit, :1], y[fit])
            recalibrated.append(log_loss(y[held_out], model.predict_proba(x[held_out, :1])[:, 1]))
        self.assertAlmostEqual(metrics["cv_log_loss"], np.mean(probe), places=3)
        actual = cv_log_loss(y, zero_shot, np.arange(400))
        self.assertAlmostEqual(actual["raw"], np.mean(raw), places=6)
        self.assertAlmostEqual(actual["recalibrated"], np.mean(recalibrated), places=4)
        self.assertLess(actual["recalibrated"], actual["raw"])

    def test_the_zero_shot_score_is_joined_by_sample_and_alone_when_the_embeddings_weigh_nothing(self):
        self.combined(informative=slice(0, 0))  # only the score tells the label
        paths, expected = [], {}
        for split, seed in (("train", 2), ("test", 3)):
            file = self.root / "features_with_label" / f"{split}_features" / "part-0.parquet"
            frame = pd.read_parquet(file).assign(prediction_time_posix=1577836800.0)
            frame.to_parquet(file)
            rng = np.random.default_rng(seed)
            logit = rng.normal(size=len(frame)) + 2.0 * frame["boolean_value"] - 6
            scores = frame[["subject_id", "prediction_time_posix"]].assign(probability=1 / (1 + np.exp(-logit)))
            paths.append(str(self.root / f"{split}_scores.parquet"))
            scores.sample(frac=1.0, random_state=seed).to_parquet(paths[-1])
            expected[split] = roc_auc_score(frame["boolean_value"], logit)
        args = dict(feature_sets=["global"], local_block_scales=[0.0], zero_shot_scores=paths)
        train.main(make_args(self.root, **args))
        metrics = metrics_of(self.root, "logistic_zero_shot")
        self.assertAlmostEqual(metrics["roc_auc"], expected["test"], places=6)
        self.assertEqual([metrics[f"{b}_scale"] for b in ("global", "local", "zero_shot")], [0.0, 0.0, 10.0])
        pd.read_parquet(paths[0]).iloc[1:].to_parquet(paths[0])
        with self.assertRaisesRegex(ValueError, "1 of the 400 samples have no zero-shot score"):
            train.read_zero_shot_logits(paths[0], pd.read_parquet(self.root / "features_with_label" / "train_features"))

    def test_blockwise_needs_combined_features(self):
        write_split(self.root, "train", 100, 0, HIDDEN, slice(0, HIDDEN))
        write_split(self.root, "test", 100, 1, HIDDEN, slice(0, HIDDEN))
        write_feature_info(self.root, HIDDEN, combined=False, global_is_last_hidden_state=False)
        with self.assertRaisesRegex(ValueError, "saved combined"):
            train.main(make_args(self.root, local_block_scales=[0.5]))


if __name__ == "__main__":
    unittest.main()
