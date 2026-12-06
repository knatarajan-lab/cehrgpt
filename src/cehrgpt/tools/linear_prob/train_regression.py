"""
Linear probe for a regression task (predict a lab value), as the regression probe of femr does.

A linear regression (features standardized) is fitted on the train features and tested on the test features, for
every feature set (see train_with_cehrgpt_features). Each one writes to linear/, linear_global/ or linear_local/:
    test_predictions/predictions.parquet   subject_id, prediction_time, y_true, y_pred
    metrics.json                           r2 as mean/std over the resamples of the test set
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from cehrgpt.tools.linear_prob.feature_io import (
    FEATURE_SETS,
    LOCAL,
    read_feature_info,
    resolve_feature_sets,
)
from cehrgpt.tools.linear_prob.train_with_cehrgpt_features import (
    BLOCKWISE,
    DEFAULT_CV_FOLDS,
    peek_num_features,
    scale_local,
    stack_features,
)

N_BOOT = 1000
KEYS = ["subject_id", "prediction_time"]


def join_numerical_labels(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The features with the numerical_value of their (subject_id, prediction_time) in the cohort labels."""
    labels = labels[KEYS + ["numerical_value"]].copy()
    # the prediction time of a feature went through a float of seconds: compare to the millisecond
    labels["prediction_time"] = pd.to_datetime(labels["prediction_time"]).dt.round("ms")
    features = features.assign(prediction_time=pd.to_datetime(features["prediction_time"]).dt.round("ms"))
    joined = features.merge(labels.drop_duplicates(KEYS), on=KEYS)
    print(f"{len(features) - len(joined)} of {len(features)} features have no label and are dropped")
    return joined.sort_values(KEYS)


def r2_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOT) -> Dict[str, Any]:
    """R2 as the mean and std over n_boot resamples of the test set; resample b is drawn with seed b, as in femr."""
    rows = pl.DataFrame({"i": np.arange(len(y_true))})
    values = []
    for b in range(n_boot):
        idx = rows.sample(n=len(y_true), with_replacement=True, seed=b)["i"].to_numpy()
        values.append(r2_score(y_true[idx], y_pred[idx]))
    return {"r2": {"mean": float(np.mean(values)), "std": float(np.std(values)), "n_boot": n_boot}}


def train_feature_set(
    args,
    linear_dir: Path,
    columns: Optional[slice],
    data: Dict[str, Any],
    local_columns: Optional[slice] = None,
    local_scales: Optional[Sequence[float]] = None,
) -> None:
    """
    Train and test the linear regression on the columns of the feature vectors, all of them when None.

    Least squares predicts the same whatever the scale of the local columns, so with local_scales (the blockwise set)
    a ridge regression is trained: the local scale and the penalty with the best cross-validated R2 (folds grouped by
    subject) are kept.
    """
    feature_train, feature_test = data["feature_train"], data["feature_test"]
    x_train, x_test = data["train_vectors"], data["test_vectors"]
    if columns is not None:
        x_train, x_test = x_train[:, columns], x_test[:, columns]
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    y_train = feature_train["numerical_value"].to_numpy(float)
    y_test = feature_test["numerical_value"].to_numpy(float)

    extra = {}
    if local_scales:
        folds = list(
            GroupKFold(n_splits=args.cv_folds).split(x_train, groups=feature_train["subject_id"].to_numpy())
        )
        model, local_scale = None, None
        for scale in local_scales:
            # the penalty is on a sum of squares over all the samples, so it has to reach large values to matter
            candidate = RidgeCV(alphas=np.logspace(-2, 6, args.num_alphas), cv=folds, scoring="r2")
            candidate.fit(scale_local(x_train, local_columns, scale), y_train)
            print(f"{linear_dir.name}: local scale {scale}, CV R2 {candidate.best_score_:.4f}")
            if model is None or candidate.best_score_ > model.best_score_:
                model, local_scale = candidate, scale
        x_test = scale_local(x_test, local_columns, local_scale)
        extra = {"local_scale": float(local_scale), "alpha": float(model.alpha_), "cv_r2": float(model.best_score_)}
    else:
        model = LinearRegression().fit(x_train, y_train)

    y_pred = model.predict(x_test)
    predictions_dir = linear_dir / "test_predictions"
    predictions_dir.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        {
            "subject_id": feature_test["subject_id"].to_numpy(),
            "prediction_time": feature_test["prediction_time"].to_numpy(),
            "y_true": y_test,
            "y_pred": y_pred,
        }
    ).to_parquet(predictions_dir / "predictions.parquet", index=False)

    metrics = {**r2_metrics(y_test, y_pred, args.n_boot), **extra}
    print(f"{linear_dir.name}:", metrics)
    with open(linear_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)


def main(args):
    features_data_dir = Path(args.features_data_dir)
    output_dir = Path(args.output_dir)
    train_dir = features_data_dir / "features_with_label" / "train_features"
    test_dir = features_data_dir / "features_with_label" / "test_features"

    info = read_feature_info(features_data_dir)
    num_features = info["num_features"] if info else peek_num_features(train_dir)
    feature_sets = resolve_feature_sets(args.feature_sets, num_features, info, args.hidden_size)
    # (result folder, columns, local columns, local scales) of every model: the vectors as saved go to linear/
    jobs = [
        (output_dir / ("linear" if columns is None else f"linear_{name}"), columns, None, None)
        for name, columns in feature_sets.items()
    ]
    if args.local_block_scales:
        # the local columns of the combined vectors; an error when the vectors were not saved combined
        local_columns = resolve_feature_sets([LOCAL], num_features, info, args.hidden_size)[LOCAL]
        jobs.append((output_dir / f"linear_{BLOCKWISE}", None, local_columns, args.local_block_scales))
    jobs = [job for job in jobs if not (job[0] / "metrics.json").exists()]
    if not jobs:
        print("The models have been trained, and skip ...")
        return

    # the cohort folder can hold the same label in several files: one of each is kept
    labels = pd.read_parquet(args.labels)
    feature_train = join_numerical_labels(pd.read_parquet(train_dir), labels)
    feature_test = join_numerical_labels(pd.read_parquet(test_dir), labels)
    data = {
        "feature_train": feature_train,
        "feature_test": feature_test,
        "train_vectors": stack_features(feature_train),
        "test_vectors": stack_features(feature_test),
    }
    for linear_dir, columns, local_columns, local_scales in jobs:
        train_feature_set(args, linear_dir, columns, data, local_columns, local_scales)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train linear regression model with cehrgpt features")
    parser.add_argument(
        "--features_data_dir",
        required=True,
        help="Directory containing training and test feature files",
    )
    parser.add_argument("--output_dir", required=True, help="Directory to save the output results")
    parser.add_argument(
        "--labels",
        required=True,
        help="The cohort labels: a parquet file or folder with subject_id, prediction_time and numerical_value",
    )
    parser.add_argument(
        "--feature_sets",
        nargs="+",
        choices=["all", *FEATURE_SETS],
        default=None,
        help="The features to train a linear regression on, as in train_with_cehrgpt_features. The saved vectors "
        "are written to linear/, the others to linear_global/ and linear_local/",
    )
    parser.add_argument(
        "--local_block_scales",
        nargs="+",
        type=float,
        help="Also train the blockwise model on combined features, written to linear_blockwise/: a ridge regression "
        "on the standardized vectors with the local columns multiplied by each of these scales (e.g. 0 0.25 0.5 1); "
        "the scale and the penalty with the best cross-validated R2 are kept",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help=f"The number of folds, grouped by subject, of the blockwise model (default: {DEFAULT_CV_FOLDS})",
    )
    parser.add_argument(
        "--num_alphas",
        type=int,
        default=10,
        help="The number of ridge penalties, log-spaced from 1e-2 to 1e6, tried by the blockwise model (default: 10)",
    )
    parser.add_argument(
        "--hidden_size",
        type=int,
        help="The hidden size of the model, for features extracted before feature_info.json was written",
    )
    parser.add_argument(
        "--n_boot", type=int, default=N_BOOT, help=f"The resamples of the test set (default: {N_BOOT})"
    )
    main(parser.parse_args())
