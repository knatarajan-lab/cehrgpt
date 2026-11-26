"""
Build the cohorts of a deployment-style evaluation at T, January 1 of each of --years.

For each T it writes <output_dir>/T<year>/cohort.parquet (person_id, index_date = the prediction time, label).
Feature extraction with --tokenized_full_dataset_path splits a cohort by the pretraining split, so
run_linear_prob.sh trains the probe on the first two kinds of rows and tests it on the third:
    train or validation, diagnosed by T     diagnosis minus 1 year, label 1
    train or validation, undiagnosed at T   last record before T minus 3 years, label 0
    test, undiagnosed at T                  T, label 1 if diagnosed after T (within --followup_years)

Usage:
    python deployment_evaluation/build_cohort.py --cohort_csv <snapshot_h1>/cohort.csv \
        --tokenized_full_dataset_path <tokenized> --output_dir <cohorts> --years 2015 2017 2019
"""

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from datasets import load_from_disk

from cehrgpt.gpt_utils import DEMOGRAPHIC_PROMPT_SIZE

HORIZON_YEARS = 1  # a case is predicted this long before its diagnosis
CONTROL_OFFSET_YEARS = 2  # a control's index date is this long before its last record
AGE_RANGE = (18, 75)


def read_tokenized_patients(tokenized_path: str, years: List[int]) -> pd.DataFrame:
    """The pretraining split of every patient and their last record before January 1 of each year."""
    cutoffs = [pd.Timestamp(f"{year}-01-01", tz="UTC").timestamp() for year in years]
    rows = []
    for split, dataset in load_from_disk(tokenized_path).items():
        for batch in dataset.select_columns(["person_id", "epoch_times"]).iter(batch_size=1000):
            for person_id, epoch_times in zip(batch["person_id"], batch["epoch_times"]):
                times = np.asarray(epoch_times[DEMOGRAPHIC_PROMPT_SIZE:], dtype=float)
                # epoch_times are sorted, so this counts the records strictly before each cutoff
                counts = np.searchsorted(times, cutoffs, side="left")
                rows.append([person_id, split] + [times[n - 1] if n else np.nan for n in counts])
    columns = [f"last_record_{year}" for year in years]
    patients = pd.DataFrame(rows, columns=["person_id", "split"] + columns)
    patients[columns] = patients[columns].apply(pd.to_datetime, unit="s")
    return patients


def in_age_range(rows: pd.DataFrame) -> pd.DataFrame:
    age = (rows["index_date"] - rows["birth_datetime"]).dt.days / 365.25
    return rows[age.between(*AGE_RANGE)]


def build_cohort(
    patients: pd.DataFrame,
    year: int,
    controls_per_case: int = 20,
    followup_years: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    The cohort at January 1 of year.

    patients: person_id, split, dx_date (NaT if never diagnosed), birth_datetime, eligible, last_record (before T).
    """
    t = pd.Timestamp(year=year, month=1, day=1)
    held_out = patients["split"] == "test"
    diagnosed = patients["dx_date"] <= t
    at_risk = ~diagnosed & patients["last_record"].notna()

    cases = patients[~held_out & diagnosed & patients["eligible"]]
    cases = cases.assign(index_date=cases["dx_date"] - pd.DateOffset(years=HORIZON_YEARS), label=1)

    # A patient diagnosed after T is a control at T
    controls = patients[~held_out & at_risk]
    offset = pd.DateOffset(years=CONTROL_OFFSET_YEARS + HORIZON_YEARS)
    controls = in_age_range(
        controls.assign(index_date=controls["last_record"].dt.normalize() - offset, label=0)
    )
    if controls_per_case and len(controls) > controls_per_case * len(cases):
        controls = controls.sample(n=controls_per_case * len(cases), random_state=seed)

    scored = patients[held_out & at_risk].assign(index_date=t)
    end = t + pd.DateOffset(years=followup_years) if followup_years else pd.Timestamp.max
    scored["label"] = (scored["dx_date"] <= end).astype(int)

    rows = pd.concat([cases, controls, in_age_range(scored)])
    # dx_date is kept so that another follow-up window can be labelled without embedding again
    return rows[["person_id", "index_date", "label", "dx_date"]]


def main(args):
    cohort = pd.read_csv(args.cohort_csv)
    for column in ("index_date", "birth_datetime"):
        cohort[column] = pd.to_datetime(cohort[column], format="mixed")
    cohort["dx_date"] = cohort["index_date"].where(cohort["label"] == 1)
    patients = cohort[["person_id", "dx_date", "birth_datetime", "eligible"]].merge(
        read_tokenized_patients(args.tokenized_full_dataset_path, args.years), on="person_id"
    )
    print(f"{len(patients):,} of the {len(cohort):,} patients are in the tokenized dataset")
    for year in args.years:
        rows = build_cohort(
            patients.rename(columns={f"last_record_{year}": "last_record"}),
            year,
            args.controls_per_case,
            args.followup_years,
            args.seed,
        )
        folder = Path(args.output_dir) / f"T{year}"
        folder.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(folder / "cohort.parquet", index=False)
        scored = (rows["index_date"] == pd.Timestamp(year=year, month=1, day=1)).rename("scored_at_T")
        print(f"T{year}: rows by scored_at_T and label\n{rows.groupby([scored, 'label']).size()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the cohorts of a deployment-style evaluation")
    parser.add_argument("--cohort_csv", required=True, help="cohort.csv of the snapshot folder")
    parser.add_argument("--tokenized_full_dataset_path", required=True)
    parser.add_argument("--output_dir", required=True, help="One folder per year is written here")
    parser.add_argument("--years", type=int, nargs="+", required=True, help="T is January 1 of these years")
    parser.add_argument(
        "--controls_per_case", type=int, default=20, help="Training controls sampled per case, 0 for all"
    )
    parser.add_argument(
        "--followup_years", type=int, help="Positives are diagnosed within this many years of T (default: ever)"
    )
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
