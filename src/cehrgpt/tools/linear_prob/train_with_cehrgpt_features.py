import argparse
import hashlib
import itertools
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as pa_dataset
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, check_cv
from sklearn.metrics import auc, log_loss, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cehrgpt.tools.linear_prob.feature_io import (
    FEATURE_SETS,
    GLOBAL,
    LOCAL,
    TASK,
    read_feature_info,
    resolve_feature_sets,
)


DEFAULT_SEED = 42
DEFAULT_CV_FOLDS = 5
# The feature set that weighs the others against the task features, or the global ones without them (train_feature_set)
BLOCKWISE = "blockwise"
# The feature set with the zero-shot score of the MOTOR head, whose L2 penalty is 1/10**2 of that of the embeddings
ZERO_SHOT = "zero_shot"
ZERO_SHOT_SCALE = 10.0


def read_validation_ids(tokenized_dataset_path: str) -> np.ndarray:
    """The patients that pretraining held out: those of the validation split of its tokenized dataset."""
    from datasets import load_from_disk

    return np.asarray(load_from_disk(tokenized_dataset_path)["validation"].unique("person_id"))


def validation_summary(labels: np.ndarray, scores: np.ndarray, subject_ids: np.ndarray) -> Dict[str, Any]:
    """The size of a validation set and the 95% interval of its ROC-AUC, from 1000 resamples of its subjects."""
    _, subjects = np.unique(subject_ids, return_inverse=True)
    num_subjects = subjects.max() + 1
    rng = np.random.default_rng(DEFAULT_SEED)
    roc_aucs = []
    for _ in range(1000):
        weights = np.bincount(rng.integers(0, num_subjects, num_subjects), minlength=num_subjects)[subjects]
        if weights[labels == 1].any() and weights[labels == 0].any():
            roc_aucs.append(roc_auc_score(labels, scores, sample_weight=weights))
    return {
        "num_samples": len(labels),
        "num_positives": int(np.sum(labels)),
        "roc_auc_95_ci": np.percentile(roc_aucs, [2.5, 97.5]).tolist(),
    }


def cv_folds(
    labels: np.ndarray, subject_ids: np.ndarray, args, validation_ids: Optional[np.ndarray] = None
) -> Union[int, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    The folds that LogisticRegressionCV picks C with.

    By default the samples of a subject are all in the same fold (StratifiedGroupKFold on subject_id): a cohort can
    have several prediction times of the same subject, and folds that split them score C on subjects the model was
    fit on, which favours a weak penalty. With --disable_group_cv_by_subject, the number of folds, which
    LogisticRegressionCV turns into an unshuffled StratifiedKFold, as the earlier results were trained.

    With validation_ids there is a single fold: fit on the other subjects, score on these.
    """
    if validation_ids is not None:
        held_out = np.isin(subject_ids, validation_ids)
        if len(np.unique(labels[held_out])) < 2:
            raise ValueError(f"The {held_out.sum()} samples of validation patients do not have both labels")
        return [(np.flatnonzero(~held_out), np.flatnonzero(held_out))]
    n_folds = getattr(args, "cv_folds", None) or DEFAULT_CV_FOLDS
    if getattr(args, "disable_group_cv_by_subject", False):
        return n_folds
    splitter = StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=getattr(args, "seed", DEFAULT_SEED)
    )
    return list(splitter.split(np.zeros(len(labels)), labels, groups=subject_ids))


def best_cv_roc_auc(model: LogisticRegressionCV) -> float:
    """The cross-validated ROC-AUC of the C that the model picked (the mean over the folds)."""
    scores = next(iter(model.scores_.values()))  # (folds, Cs), one entry for a binary label
    return float(scores.mean(axis=0).max())


def held_out_logits(model: LogisticRegressionCV, features: np.ndarray, folds) -> List[np.ndarray]:
    """The logits of each fold's held-out samples with the C that the model picked, from the fit without them."""
    best_c = next(iter(model.scores_.values())).mean(axis=0).argmax()
    coefficients = next(iter(model.coefs_paths_.values()))[:, best_c]  # the intercept is the last one
    return [features[test] @ c[:-1] + c[-1] for (_, test), c in zip(folds, coefficients)]


def order_samples(df: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """
    The samples ordered by subject_id and prediction_time, and then shuffled with the seed.

    The feature files have random names, so the order in which the files of a folder are read, and the samples in it,
    differs from one run to the next. This puts the samples in an order that depends on the samples and the seed only.
    Samples of the same subject and time (the same sample extracted twice) are ordered by their label and their first
    feature, which does not depend on the files either.
    """
    first_feature = np.fromiter(
        (np.asarray(features).flat[0] if len(features) else 0.0 for features in df["features"]),
        dtype=float,
        count=len(df),
    )
    # np.lexsort sorts by the last key first
    order = np.lexsort(
        (
            first_feature,
            df["boolean_value"].to_numpy().astype(int),
            pd.to_datetime(df["prediction_time"]).to_numpy(),
            df["subject_id"].to_numpy(),
        )
    )
    return df.iloc[order].sample(frac=1.0, random_state=seed, replace=False)


def stack_features(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["features"].apply(lambda x: np.array(x).flatten()))


def read_zero_shot_logits(path: str, df: pd.DataFrame) -> np.ndarray:
    """The logits of the outcome_scores.parquet of zero_shot_motor_predictions for the samples of df, (rows, 1)."""
    keys = ["subject_id", "prediction_time_posix"]
    scores = pd.read_parquet(path).drop_duplicates(keys).set_index(keys)["probability"]
    p = scores.reindex(pd.MultiIndex.from_frame(df[keys])).to_numpy(dtype=np.float64)
    if np.isnan(p).any():
        raise ValueError(f"{np.isnan(p).sum()} of the {len(p)} samples have no zero-shot score in {path}")
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))[:, None]


def prepare_dataset(
    df: pd.DataFrame,
    feature_processor: Dict[str, Union[StandardScaler, OneHotEncoder]],
    features: Optional[np.ndarray] = None,
    columns: Optional[slice] = None,
) -> Dict[str, Any]:
    """
    The scaled features and the labels of df.

    features are the stacked feature vectors of df when the caller has them already, and columns are the
    part of each vector to use (the global or the local features), all of it when None.
    """
    age_scaler = feature_processor["age_scaler"]
    gender_encoder = feature_processor["gender_encoder"]
    race_encoder = feature_processor["race_encoder"]
    feature_scaler = feature_processor["feature_scaler"]

    age_scaler.transform(df[["age_at_index"]].to_numpy())

    one_hot_gender = gender_encoder.transform(
        np.expand_dims(df.gender_concept_id.to_numpy(), axis=1)
    )
    one_hot_race = race_encoder.transform(
        np.expand_dims(df.race_concept_id.to_numpy(), axis=1)
    )

    if features is None:
        features = stack_features(df)
    if columns is not None:
        features = features[:, columns]
    features = feature_scaler.transform(features)
    # features = np.hstack(
    #     [scaled_age, one_hot_gender.toarray(), one_hot_race.toarray(), features]
    # )
    return {
        "subject_id": df["subject_id"].to_numpy(),
        "prediction_time": df["prediction_time"].tolist(),
        "features": features,
        "boolean_value": df["boolean_value"].to_numpy(),
    }


DEFAULT_WANDB_PROJECT = "cehrgpt-linear-probing"


def init_wandb(
    args, output_dir: Path, config: Dict[str, Any], variant: Optional[str] = None
) -> Optional[Any]:
    """
    Start the wandb run of this linear probing result, or return None unless --report_to wandb.

    The run is identified by the output directory, so running the same cohort again resumes and
    updates its run instead of creating a new one. By default the run is named <cohort>/<model>
    and grouped by <model>, which is the layout run_linear_prob.sh writes (<output>/<cohort>/<model>).
    A feature set other than the vectors as saved (global or local) is a run of its own: <cohort>/<model>/<set>.
    """
    if args.report_to != "wandb":
        return None
    try:
        import wandb
    except ImportError as e:
        raise ImportError(
            "--report_to wandb needs the wandb package, install it with `pip install wandb`"
        ) from e
    resolved = output_dir.resolve()
    return wandb.init(
        project=args.wandb_project
        or os.environ.get("WANDB_PROJECT")
        or DEFAULT_WANDB_PROJECT,
        group=args.wandb_group or resolved.name,
        name=(args.wandb_run_name or f"{resolved.parent.name}/{resolved.name}")
        + (f"/{variant}" if variant else ""),
        id=hashlib.sha1((str(resolved) + (f"/{variant}" if variant else "")).encode()).hexdigest()[:16],
        resume="allow",
        dir=str(resolved),
        config=config,
    )


def report_to_wandb(
    args,
    output_dir: Path,
    metrics: Dict[str, float],
    config: Dict[str, Any],
    variant: Optional[str] = None,
) -> None:
    run = init_wandb(args, output_dir, config, variant)
    if run is None:
        return
    run.log(metrics)
    run.summary.update(metrics)
    run.finish()


def peek_num_features(train_dir: Path) -> int:
    """The width of the feature vectors, from one row (the whole dataset is not read)."""
    row = pa_dataset.dataset(str(train_dir), format="parquet").head(1, columns=["features"])
    return len(row.column("features")[0].as_py())


def variant_paths(output_dir: Path, name: str, as_saved: bool):
    """
    Where the processor and the results of a feature set go.

    The vectors as they were saved keep the paths of a single model (logistic/), which meds-evaluation and the
    earlier results use; the global and local features get logistic_global/ and logistic_local/ next to it.
    """
    logistic_dir = output_dir / ("logistic" if as_saved else f"logistic_{name}")
    # The processor is next to the model it was fitted for
    return logistic_dir / "feature_processor.pickle", logistic_dir


def scale_blocks(
    features: np.ndarray, block_columns: Dict[str, slice], scales: Dict[str, float]
) -> np.ndarray:
    """The (standardized) features with the columns of each block multiplied by its scale."""
    features = features.copy() if scales else features
    for block, scale in scales.items():
        features[:, block_columns[block]] *= scale
    return features


def train_feature_set(
    args,
    name: str,
    columns: Optional[slice],
    data: Dict[str, Any],
    features_data_dir: Path,
    output_dir: Path,
    block_columns: Optional[Dict[str, slice]] = None,
    block_scales: Optional[Dict[str, Sequence[float]]] = None,
) -> None:
    """
    Train and test the logistic regression on one feature set: columns of each feature vector, or all of it (None)
    for the vectors as they were saved, which keep the paths of a single model.

    With block_scales (the blockwise set), each of block_columns (the global and the local features next to the task
    ones, or the local features next to the global ones) in the standardized vectors is multiplied by one of its
    scales, and of all the combinations the one whose best C has the highest cross-validated ROC-AUC is kept.
    Multiplying a block by a is the same as an L2 penalty 1/a**2 times stronger on it than on the features without a
    scale, so this gives every block its own penalty; 0 leaves the block out.
    """
    as_saved = columns is None and not block_scales
    feature_train, feature_test = data["feature_train"], data["feature_test"]
    feature_processor_path, logistic_dir = variant_paths(output_dir, name, as_saved)
    logistic_dir.mkdir(exist_ok=True, parents=True)
    wandb_variant = None if as_saved else name

    def vectors(split_features: np.ndarray) -> np.ndarray:
        return split_features if columns is None else split_features[:, columns]

    if feature_processor_path.exists():
        with open(feature_processor_path, "rb") as f:
            feature_processor = pickle.load(f)
    else:
        feature_scaler, age_scaler, gender_encoder, race_encoder = (
            StandardScaler(),
            StandardScaler(),
            OneHotEncoder(handle_unknown="ignore"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        feature_scaler = feature_scaler.fit(vectors(data["train_vectors"]))
        age_scaler = age_scaler.fit(feature_train[["age_at_index"]].to_numpy())
        gender_encoder = gender_encoder.fit(
            feature_train[["gender_concept_id"]].to_numpy()
        )
        race_encoder = race_encoder.fit(feature_train[["race_concept_id"]].to_numpy())
        feature_processor = {
            "feature_scaler": feature_scaler,
            "age_scaler": age_scaler,
            "gender_encoder": gender_encoder,
            "race_encoder": race_encoder,
        }
        with open(feature_processor_path, "wb") as f:
            pickle.dump(feature_processor, f)

    logistic_test_result_file = logistic_dir / "metrics.json"
    logistic_model_file = logistic_dir / "model.pickle"
    if logistic_model_file.exists():
        print(
            f"The logistic regression model already exist, loading it from {logistic_model_file}"
        )
        with open(logistic_model_file, "rb") as f:
            model = pickle.load(f)
    else:
        train_dataset = prepare_dataset(
            feature_train, feature_processor, data["train_vectors"], columns
        )
        folds = cv_folds(
            train_dataset["boolean_value"], train_dataset["subject_id"], args, data["validation_ids"]
        )
        model, best_scales, cv_by_scales = None, {}, {}
        # one combination without scales when the set is not the blockwise one
        for combination in itertools.product(*(block_scales or {}).values()):
            scales = dict(zip(block_scales or {}, combination))
            candidate = LogisticRegressionCV(
                Cs=getattr(args, "num_cs", None) or 10,
                cv=folds,
                scoring="roc_auc",
                random_state=getattr(args, "seed", DEFAULT_SEED),
                max_iter=1000,
                n_jobs=8,
            )
            candidate.fit(
                scale_blocks(train_dataset["features"], block_columns, scales),
                train_dataset["boolean_value"],
            )
            if scales:
                label = ", ".join(f"{block} {scale}" for block, scale in scales.items())
                cv_by_scales[label] = best_cv_roc_auc(candidate)
                print(f"Logistic ({name}): scales {label}, CV ROC-AUC {cv_by_scales[label]:.4f}")
            if model is None or best_cv_roc_auc(candidate) > best_cv_roc_auc(model):
                model, best_scales = candidate, scales
        if best_scales:
            # the scales are part of the model: the test features are scaled the same way
            model.block_scales_ = best_scales
            model.cv_roc_auc_by_scales_ = cv_by_scales
        # model is refit on all the subjects: score the held-out ones with the fits that did not see them
        features = scale_blocks(train_dataset["features"], block_columns, best_scales)
        labels, subject_ids = train_dataset["boolean_value"], train_dataset["subject_id"]
        folds = list(check_cv(folds, labels, classifier=True).split(features, labels))
        logits = held_out_logits(model, features, folds)
        model.cv_log_loss_ = float(
            np.mean([log_loss(labels[test], 1 / (1 + np.exp(-z))) for (_, test), z in zip(folds, logits)])
        )
        if data["validation_ids"] is not None:
            held_out = folds[0][1]
            model.validation_ = validation_summary(labels[held_out], logits[0], subject_ids[held_out])
        with open(logistic_model_file, "wb") as f:
            pickle.dump(model, f)

    test_dataset = prepare_dataset(
        feature_test, feature_processor, data["test_vectors"], columns
    )
    if block_scales:
        test_dataset["features"] = scale_blocks(
            test_dataset["features"], block_columns, model.block_scales_
        )

    y_pred = model.predict_proba(test_dataset["features"])[:, 1]
    logistic_predictions = pl.DataFrame(
        {
            "subject_id": test_dataset["subject_id"].tolist(),
            "prediction_time": test_dataset["prediction_time"],
            "predicted_boolean_probability": y_pred.tolist(),
            "predicted_boolean_value": None,
            "boolean_value": test_dataset["boolean_value"].astype(bool).tolist(),
        }
    )
    logistic_predictions = logistic_predictions.with_columns(
        pl.col("predicted_boolean_value").cast(pl.Boolean())
    )
    logistic_test_predictions = logistic_dir / "test_predictions"
    logistic_test_predictions.mkdir(exist_ok=True, parents=True)
    logistic_predictions.write_parquet(logistic_test_predictions / "predictions.parquet")

    roc_auc = roc_auc_score(test_dataset["boolean_value"], y_pred)
    precision, recall, _ = precision_recall_curve(test_dataset["boolean_value"], y_pred)
    pr_auc = auc(recall, precision)

    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        # how C was picked, to compare the cross-validated ROC-AUC with the test one
        "cv_roc_auc": best_cv_roc_auc(model),
        # None for a saved model from before it was computed
        "cv_log_loss": getattr(model, "cv_log_loss_", None),
        "C": float(model.C_[0]),
        "cv": "stratified" if getattr(args, "disable_group_cv_by_subject", False) else "grouped by subject",
    }
    if data["validation_ids"] is not None:
        metrics.update({"cv": "validation patients of pretraining", "validation": model.validation_})
    if block_scales:
        metrics.update({f"{block}_scale": scale for block, scale in model.block_scales_.items()})
        metrics["cv_roc_auc_by_scales"] = model.cv_roc_auc_by_scales_
    print(f"Logistic ({name}):", features_data_dir.name, metrics)
    with open(logistic_test_result_file, "w") as f:
        json.dump(metrics, f, indent=4)

    report_to_wandb(
        args,
        output_dir,
        metrics,
        {
            "features_data_dir": str(features_data_dir),
            "feature_set": name,
            "num_train_samples": len(feature_train),
            "num_test_samples": len(feature_test),
            "num_features": int(test_dataset["features"].shape[-1]),
            "test_positive_rate": float(np.mean(test_dataset["boolean_value"])),
        },
        wandb_variant,
    )


def main(args):
    features_data_dir = Path(args.features_data_dir)
    output_dir = Path(args.output_dir)
    train_dir = features_data_dir / "features_with_label" / "train_features"
    test_dir = features_data_dir / "features_with_label" / "test_features"

    # The feature sets that the saved vectors allow: the vectors as saved, and when they were saved combined
    # (global | local, twice the hidden size) also the global and the local features on their own
    info = read_feature_info(features_data_dir)
    num_features = info["num_features"] if info else peek_num_features(train_dir)
    feature_sets = resolve_feature_sets(
        getattr(args, "feature_sets", None),
        num_features,
        info,
        getattr(args, "hidden_size", None),
    )
    print(f"Training the feature sets {list(feature_sets)} of {num_features}-wide features")

    pending = {}
    for name, columns in feature_sets.items():
        _, logistic_dir = variant_paths(output_dir, name, columns is None)
        logistic_test_result_file = logistic_dir / "metrics.json"
        if logistic_test_result_file.exists():
            print(f"The {name} models have been trained, and skip ...")
            # Report the existing results too, so that turning wandb on for a finished cohort fills it in
            with open(logistic_test_result_file) as f:
                report_to_wandb(
                    args,
                    output_dir,
                    json.load(f),
                    {"features_data_dir": str(features_data_dir), "feature_set": name},
                    None if columns is None else name,
                )
        else:
            pending[name] = columns
    block_scales = getattr(args, "local_block_scales", None)
    block_columns = None
    if block_scales:
        # the task features keep a weight of 1, or the global ones without them; an error for the global ones alone
        layout = info["layout"] if info else []
        blocks = [name for name in layout if name != (TASK if TASK in layout else GLOBAL)] or [LOCAL]
        block_columns = resolve_feature_sets(blocks, num_features, info, getattr(args, "hidden_size", None))
    blockwise_dir = variant_paths(output_dir, BLOCKWISE, False)[1]
    train_blockwise = bool(block_scales) and not (blockwise_dir / "metrics.json").exists()
    zero_shot_scores = getattr(args, "zero_shot_scores", None)
    zero_shot_dir = variant_paths(output_dir, ZERO_SHOT, False)[1]
    train_zero_shot = bool(zero_shot_scores) and not (zero_shot_dir / "metrics.json").exists()
    if train_zero_shot and not block_scales:
        raise ValueError("--zero_shot_scores needs --local_block_scales, the weights of the embeddings next to the score")
    if not pending and not train_blockwise and not train_zero_shot:
        return

    feature_train = pd.read_parquet(train_dir)
    feature_test = pd.read_parquet(test_dir)

    # The order of the samples does not depend on the files that they were read from
    seed = getattr(args, "seed", DEFAULT_SEED)
    feature_train = order_samples(feature_train, seed)
    feature_test = order_samples(feature_test, seed)
    validation_path = getattr(args, "validation_dataset_path", None)
    data = {
        "feature_train": feature_train,
        "feature_test": feature_test,
        # stacked once for all the feature sets, which only differ in the columns that they use
        "train_vectors": stack_features(feature_train),
        "test_vectors": stack_features(feature_test),
        "validation_ids": read_validation_ids(validation_path) if validation_path else None,
    }
    for name, columns in pending.items():
        train_feature_set(args, name, columns, data, features_data_dir, output_dir)
    if train_blockwise:
        train_feature_set(
            args, BLOCKWISE, None, data, features_data_dir, output_dir, block_columns,
            {block: block_scales for block in block_columns},
        )
    if train_zero_shot:
        for split, path in zip(("train", "test"), zero_shot_scores):
            logits = read_zero_shot_logits(path, data[f"feature_{split}"])
            data[f"{split}_vectors"] = np.hstack([data[f"{split}_vectors"], logits])
        # the score takes the place of the global features as what the others are weighed against
        if GLOBAL not in block_columns:
            block_columns = {GLOBAL: slice(0, block_columns[LOCAL].start), **block_columns}
        train_feature_set(
            args, ZERO_SHOT, None, data, features_data_dir, output_dir,
            {**block_columns, ZERO_SHOT: slice(num_features, num_features + 1)},
            {**{block: block_scales for block in block_columns}, ZERO_SHOT: [getattr(args, "zero_shot_scale", ZERO_SHOT_SCALE)]},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train logistic regression model with cehrgpt features"
    )
    parser.add_argument(
        "--features_data_dir",
        required=True,
        help="Directory containing training and test feature files",
    )
    parser.add_argument(
        "--output_dir", required=True, help="Directory to save the output results"
    )
    parser.add_argument(
        "--feature_sets",
        nargs="+",
        choices=["all", *FEATURE_SETS],
        default=None,
        help="The features to train a logistic regression on: concatenated (the saved vectors), global (the linear "
        "probe state), task (the embeddings of the patient for MOTOR tasks, extracted with --motor_task_features) "
        "and local (the last token state). The global and the local features "
        "can only be told apart in features that were extracted with --combine_global_local_features true "
        "(twice the hidden size). Default: all of them when the features allow, else the saved vectors. "
        "The saved vectors are written to logistic/, the others to logistic_global/, logistic_task/ and logistic_local/",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="The seed of the shuffle of the samples (they are first ordered by subject_id and prediction_time, "
        "so the order does not depend on the feature files) and of the logistic regression (default: 42)",
    )
    parser.add_argument(
        "--disable_group_cv_by_subject",
        action="store_true",
        help="Pick C with an unshuffled StratifiedKFold, as the earlier results were trained. By default all the "
        "samples of a subject are kept in the same fold (StratifiedGroupKFold on subject_id)",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help=f"The number of cross-validation folds that C is picked with (default: {DEFAULT_CV_FOLDS})",
    )
    parser.add_argument(
        "--validation_dataset_path",
        help="Pick C, and the block scales, on the patients that pretraining held out instead of with "
        "cross-validation: the tokenized dataset of pretraining, whose validation split names them. The model is "
        "then fit on all the training samples. Use another --output_dir than for the cross-validated results",
    )
    parser.add_argument(
        "--num_cs",
        type=int,
        default=10,
        help="The number of values of C, log-spaced from 1e-4 to 1e4, that are tried (default: 10)",
    )
    parser.add_argument(
        "--local_block_scales",
        nargs="+",
        type=float,
        help="Also train the blockwise model, written to logistic_blockwise/: the standardized local features, and the "
        "global features when the task features were extracted, are each multiplied by one of these scales (e.g. "
        "0 0.25 0.5 1) and the combination with the best cross-validated ROC-AUC is kept, which gives every block its "
        "own L2 penalty. All 0 is the task features alone (the global ones without them), all 1 the concatenated ones",
    )
    parser.add_argument(
        "--zero_shot_scores",
        nargs=2,
        metavar=("TRAIN", "TEST"),
        help="Also train on the zero-shot score of the MOTOR head next to the embeddings, written to "
        "logistic_zero_shot/: the outcome_scores.parquet of zero_shot_motor_predictions for the train and for the test "
        "features. The score is hardly penalized, and the global and the local features are each multiplied by one of "
        "--local_block_scales",
    )
    parser.add_argument(
        "--zero_shot_scale",
        type=float,
        default=ZERO_SHOT_SCALE,
        help="What the standardized zero-shot score is multiplied by: its L2 penalty is 1/scale**2 of that of an "
        f"embedding with a scale of 1 (default: {ZERO_SHOT_SCALE})",
    )
    parser.add_argument(
        "--hidden_size",
        type=int,
        help="The hidden size of the model, for features extracted before feature_info.json was written "
        "(the file normally tells it)",
    )
    parser.add_argument(
        "--report_to",
        choices=["none", "wandb"],
        default="none",
        help="Log the ROC-AUC and PR-AUC to wandb (default: none)",
    )
    parser.add_argument(
        "--wandb_project",
        help=f"wandb project (default: $WANDB_PROJECT, else {DEFAULT_WANDB_PROJECT})",
    )
    parser.add_argument(
        "--wandb_group",
        help="wandb run group (default: the name of the output directory, i.e. the model)",
    )
    parser.add_argument(
        "--wandb_run_name",
        help="wandb run name (default: <parent directory>/<output directory>, i.e. <cohort>/<model>)",
    )
    main(parser.parse_args())
