"""
Time-to-event probe on saved cehrgpt features: a linear DeepHit head scored by the IPCW C-index.

Blockwise like logistic_blockwise: the standardized local columns are multiplied by a scale that is chosen
with the other hyperparameters. Needs the survival extra: pip install "cehrgpt[survival]".
Writes to <output_dir>/deephit_blockwise:
    tte_predictions.parquet   subject_id, prediction_time, time_to_event, tte_label, risk
    metrics.json              cindex as mean/std over the test-set resamples, and the local scale
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
import torchtuples as tt
from joblib import Parallel, delayed
from pycox.models import DeepHitSingle
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_ipcw

from cehrgpt.tools.linear_prob.feature_io import LOCAL, read_feature_info, resolve_feature_sets
from cehrgpt.tools.linear_prob.train_with_cehrgpt_features import (
    DEFAULT_SEED,
    order_samples,
    scale_local,
    stack_features,
)

KEYS = ["subject_id", "prediction_time"]


def read_tte_labels(tte_dir: str) -> pd.DataFrame:
    """One row per subject_id and prediction_time: time_to_event (days) and tte_label (event or censored)."""
    df = pd.read_parquet(tte_dir).rename(columns={"time_to_event_days": "time_to_event"})
    df["prediction_time"] = pd.to_datetime(df["prediction_time"]).astype("datetime64[ns]")
    return df[KEYS + ["time_to_event", "tte_label"]].drop_duplicates(subset=KEYS)


def read_features(features_dir: Path, labels: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The saved features that have a time-to-event label, in an order that does not depend on the files."""
    df = order_samples(pd.read_parquet(features_dir), seed)
    df["prediction_time"] = pd.to_datetime(df["prediction_time"]).astype("datetime64[ns]")
    return df.merge(labels, on=KEYS).reset_index(drop=True)


def deephit_probe(train, test, truncation, seed, local_columns, local_scales):
    """
    Linear DeepHit head; hyperparameters and the local scale chosen on a held-out part of train.

    Returns the test risk and the chosen local scale.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 80% fit, 10% early stopping, 10% hyperparameter selection
    val = train.sample(frac=0.2, replace=False, random_state=seed)
    fit = train.drop(val.index)
    hyper = val.sample(frac=0.5, replace=False, random_state=seed)
    val = val.drop(hyper.index)

    scaler = StandardScaler().fit(stack_features(fit))
    x = lambda df: scaler.transform(stack_features(df)).astype(np.float32)
    y = lambda df: (df["time_to_event"].to_numpy(float), df["tte_label"].to_numpy(int))
    labtrans = DeepHitSingle.label_transform(100)  # 100 discrete time bins
    x_fit, y_fit = x(fit), labtrans.fit_transform(*y(fit))
    x_val, y_val = x(val), labtrans.transform(*y(val))
    x_hyper, y_hyper = x(hyper), labtrans.transform(*y(hyper))

    best_loss, best_model, best_params = np.inf, None, None
    grid = {"dropout": [0, 0.1], "lr": [1e-3, 1e-4], "batch": [1024, 2048], "local_scale": local_scales}
    for params in ParameterGrid(grid):
        scaled = lambda features: scale_local(features, local_columns, params["local_scale"])
        net = tt.practical.MLPVanilla(x_fit.shape[1], [], labtrans.out_features, True, params["dropout"])
        model = DeepHitSingle(net, tt.optim.Adam, duration_index=labtrans.cuts)
        model.optimizer.set_lr(params["lr"])
        model.fit(
            scaled(x_fit), y_fit, params["batch"], 1000, [tt.callbacks.EarlyStopping()],
            val_data=(scaled(x_val), y_val),
        )
        loss = model.score_in_batches(scaled(x_hyper), y_hyper)["loss"]
        if loss < best_loss:
            best_loss, best_model, best_params = loss, model, params
    print(f"DeepHit best params: {best_params}, loss {best_loss:.4f}")

    # rows: time bins, columns: test rows
    surv = best_model.predict_surv_df(scale_local(x(test), local_columns, best_params["local_scale"]))
    row = int(np.argmin(np.abs(surv.index.to_numpy() - truncation)))
    print(f"risk read at the time bin closest to {truncation} days: {surv.index[row]:.1f} days")
    return 1.0 - surv.iloc[row].to_numpy(), best_params["local_scale"]


def survival_array(df: pd.DataFrame) -> np.ndarray:
    return np.array(
        list(zip(df["tte_label"].astype(bool), df["time_to_event"].astype(float))),
        dtype=[("e", bool), ("t", float)],
    )


def cindex_resamples(bs, train, test, risk, tau):
    out = []
    for b in bs:
        # the rows that meds-evaluation draws with seed b
        idx = pl.DataFrame({"i": np.arange(len(test))}).sample(n=len(test), with_replacement=True, seed=b)["i"]
        idx = idx.to_numpy()
        try:
            out.append(concordance_index_ipcw(train, test[idx], risk[idx], tau=tau)[0])
        except ValueError:  # no event in this resample: the C-index is undefined
            pass
    return out


def main(args):
    output_dir = Path(args.output_dir) / "deephit_blockwise"
    metrics_file = output_dir / "metrics.json"
    if metrics_file.exists():
        print(f"The DeepHit probe has been trained, and skip ... {metrics_file}")
        return
    output_dir.mkdir(exist_ok=True, parents=True)

    labels = read_tte_labels(args.tte_dir)
    features_dir = Path(args.features_data_dir) / "features_with_label"
    train = read_features(features_dir / "train_features", labels, args.seed)
    test = read_features(features_dir / "test_features", labels, args.seed)
    print(f"TTE train rows: {len(train)}, test rows: {len(test)}")

    # the local columns of the combined vectors; an error when the vectors were not saved combined
    info = read_feature_info(Path(args.features_data_dir))
    num_features = info["num_features"] if info else len(train["features"].iloc[0])
    local_columns = resolve_feature_sets([LOCAL], num_features, info, args.hidden_size)[LOCAL]

    pred = test[KEYS + ["time_to_event", "tte_label"]].copy()
    pred["risk"], local_scale = deephit_probe(
        train, test, args.truncation, args.seed, local_columns, args.local_block_scales
    )
    pred.to_parquet(output_dir / "tte_predictions.parquet", index=False)

    # IPCW C-index up to the truncation day; the train rows estimate the censoring distribution
    chunks = np.array_split(np.arange(args.n_boot), args.n_jobs)
    values = Parallel(n_jobs=args.n_jobs)(
        delayed(cindex_resamples)(
            c, survival_array(train), survival_array(test), pred["risk"].to_numpy(float), args.truncation
        )
        for c in chunks
    )
    values = [v for chunk in values for v in chunk]
    metrics = {
        "cindex": {"mean": float(np.mean(values)), "std": float(np.std(values)), "n_boot": len(values)},
        "local_scale": float(local_scale),
    }
    print("DeepHit:", Path(args.features_data_dir).name, metrics)
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a time-to-event (DeepHit) probe with cehrgpt features")
    parser.add_argument(
        "--features_data_dir", required=True, help="Directory containing training and test feature files"
    )
    parser.add_argument("--output_dir", required=True, help="Directory to save the output results")
    parser.add_argument(
        "--tte_dir",
        required=True,
        help="Parquet folder of the time-to-event labels: subject_id, prediction_time, time_to_event, tte_label",
    )
    parser.add_argument("--truncation", type=float, required=True, help="C-index horizon in days")
    parser.add_argument(
        "--local_block_scales",
        nargs="+",
        type=float,
        default=[0, 0.25, 0.5, 1],
        help="The scales tried for the standardized local columns: 0 is the global features alone, 1 the concatenated",
    )
    parser.add_argument(
        "--hidden_size", type=int, help="The hidden size of the model, for features without feature_info.json"
    )
    parser.add_argument("--n_boot", type=int, default=1000, help="Test-set resamples of the C-index")
    parser.add_argument("--n_jobs", type=int, default=16, help="CPU workers for the C-index resamples")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    main(parser.parse_args())
