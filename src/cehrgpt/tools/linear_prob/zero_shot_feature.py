from pathlib import Path

import numpy as np
import pandas as pd

from cehrgpt.tools import zero_shot_motor_predictions


def zero_shot_logits(args, features_folder: Path, output_dir: Path, df: pd.DataFrame) -> np.ndarray:
    """The zero-shot logits (rows, 1) of args.zero_shot_task for the samples of df, which were read from features_folder."""
    window, *concepts = args.zero_shot_task
    zero_shot_motor_predictions.main([
        "--model_path", args.model_path,
        "--tokenizer_path", args.tokenizer_path or args.model_path,
        "--features_folder", str(features_folder),
        "--output_dir", str(output_dir),
        "--outcome_concepts", *concepts,
        "--outcome_window", window,
        "--windows", window,
        "--device", "cpu",
    ])
    keys = ["subject_id", "prediction_time_posix"]
    scores = pd.read_parquet(output_dir / "outcome_scores.parquet").drop_duplicates(keys).set_index(keys)["probability"]
    p = scores.reindex(pd.MultiIndex.from_frame(df[keys])).to_numpy(dtype=np.float64).clip(1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))[:, None]
