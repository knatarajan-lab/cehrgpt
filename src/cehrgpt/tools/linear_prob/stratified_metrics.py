"""
ROC-AUC and PR-AUC of saved predictions by age group, gender and race, with patient-level bootstrap intervals.

The demographics can be any parquet files with subject_id (or person_id) and the columns to stratify by, e.g. the
test features of a linear probing run. They are matched to the predictions by subject_id and prediction_time, or by
subject_id alone when they have no prediction_time (one row per patient). A column they do not have is skipped.
With --vocab_dir the gender and race groups are named by their OMOP concept_name instead of the concept id.

Usage:
    python -m cehrgpt.tools.linear_prob.stratified_metrics \
        --predictions <output_dir>/logistic/test_predictions \
        --demographics <output_dir>/features_with_label/test_features
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import polars as pl

from cehrgpt.tools.bootstrap_ci import (
    LABEL_COLUMN,
    SCORE_COLUMN,
    SUBJECT_COLUMN,
    bootstrap_confidence_intervals,
    create_arg_parser,
)

TIME_COLUMN = "prediction_time"
AGE_GROUP = "age_group"


def parquet_files(paths: Sequence[str]) -> List[str]:
    files: List[str] = []
    for path in map(Path, paths):
        files.extend(map(str, sorted(path.rglob("*.parquet")) if path.is_dir() else [path]))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {list(paths)}")
    return files


def read_columns(files: Sequence[str], columns: Sequence[str]) -> pl.DataFrame:
    # Scanned one by one: the other columns can differ between the files
    return pl.concat(pl.scan_parquet(file).select(columns) for file in files).collect()


def add_age_group(df: pl.DataFrame, age_column: str, age_bins: Sequence[int]) -> pl.DataFrame:
    """Add age_group: with the bins 18 45 65 the groups are 0-17, 18-44, 45-64 and 65+."""
    bins = [0, *age_bins]
    labels = [f"{low}-{high - 1}" for low, high in zip(bins, bins[1:])] + [f"{bins[-1]}+"]
    return df.with_columns(
        pl.col(age_column).cut(age_bins, labels=labels, left_closed=True).cast(pl.String).alias(AGE_GROUP)
    )


def add_concept_names(df: pl.DataFrame, columns: Sequence[str], vocab_dir: str) -> pl.DataFrame:
    """Replace the concept ids in columns with their names in the OMOP concept table, <vocab_dir>/concept."""
    concept_ids = pl.concat(df[column].cast(pl.Int64) for column in columns).unique()
    concept = (
        pl.scan_parquet(Path(vocab_dir).expanduser() / "concept" / "*.parquet")
        .filter(pl.col("concept_id").is_in(concept_ids.to_list()))
        .select(pl.col("concept_id").cast(pl.Int64), "concept_name")
        .collect()
    )
    # An id that the table does not have stays as it is
    return df.with_columns(
        pl.col(column)
        .cast(pl.Int64)
        .replace_strict(
            concept["concept_id"], concept["concept_name"], default=pl.col(column).cast(pl.String), return_dtype=pl.String
        )
        for column in columns
    )


def join_demographics(predictions: pl.DataFrame, demographics: pl.DataFrame) -> pl.DataFrame:
    """The predictions with the demographics of their sample, null where there are none."""
    time_keys = [TIME_COLUMN] if TIME_COLUMN in demographics.columns else []
    keys = [SUBJECT_COLUMN, *time_keys]
    # The two sides can store the id and the time with different types (int32 / int64, ns / us)
    casts = [pl.col(SUBJECT_COLUMN).cast(pl.Int64), *(pl.col(c).cast(pl.Datetime("us")) for c in time_keys)]
    # A sample that was extracted twice must not duplicate its prediction
    demographics = demographics.with_columns(casts).unique(subset=keys, keep="first", maintain_order=True)
    return predictions.with_columns(casts).join(demographics, on=keys, how="left")


def stratified_metrics(df: pl.DataFrame, columns: Sequence[str], **bootstrap_options: Any) -> Dict[str, Any]:
    """The result of bootstrap_confidence_intervals for every value of every column."""
    result: Dict[str, Any] = {}
    for column in columns:
        result[column] = {}
        for (value,), group in df.drop_nulls(column).sort(column).group_by(column, maintain_order=True):
            y = group[LABEL_COLUMN].cast(pl.Int8).to_numpy()
            if y.min() == y.max():
                # A group without both classes has no AUC
                result[column][str(value)] = {
                    "n_labels": len(y),
                    "n_patients": group[SUBJECT_COLUMN].n_unique(),
                    "prevalence": float(y.mean()),
                }
                continue
            result[column][str(value)] = bootstrap_confidence_intervals(
                group[SUBJECT_COLUMN].to_numpy(), y, group[SCORE_COLUMN].to_numpy(), **bootstrap_options
            )
    return result


def main(args) -> Dict[str, Any]:
    demographic_files = parquet_files(args.demographics)
    available = pl.scan_parquet(demographic_files[0]).collect_schema().names()
    id_column = SUBJECT_COLUMN if SUBJECT_COLUMN in available else "person_id"
    requested = [args.age_column, *args.group_columns]
    columns = [c for c in requested if c in available]
    if len(columns) < len(requested):
        print(f"The demographics do not have {sorted(set(requested) - set(columns))}, which are skipped")
    time_columns = [TIME_COLUMN] if TIME_COLUMN in available else []
    demographics = read_columns(demographic_files, [id_column, *time_columns, *columns]).rename(
        {id_column: SUBJECT_COLUMN}
    )
    predictions = read_columns(
        parquet_files(args.predictions), [SUBJECT_COLUMN, *time_columns, LABEL_COLUMN, SCORE_COLUMN]
    ).drop_nulls()

    df = join_demographics(predictions, demographics)
    if args.age_column in columns:
        df = add_age_group(df, args.age_column, args.age_bins)
        columns[columns.index(args.age_column)] = AGE_GROUP
    if args.vocab_dir:
        df = add_concept_names(df, [c for c in columns if c != AGE_GROUP], args.vocab_dir)
    options = ("n_boot", "alpha", "pr_auc", "plus_minus", "n_jobs", "seed")
    result = stratified_metrics(df, columns, **{option: getattr(args, option) for option in options})
    for column, groups in result.items():
        print(f"{column} ({df[column].null_count():,} predictions without it)")
        for value, stats in groups.items():
            aucs = f"ROC-AUC {stats['roc_auc_text']}  PR-AUC {stats['pr_auc_text']}" if "roc_auc" in stats else ""
            counts = f"n={stats['n_labels']:,} patients={stats['n_patients']:,} prevalence={stats['prevalence']:.1%}"
            print(f"  {value}: {counts} {aucs}")

    output_file = Path(args.output_file or Path(args.predictions[0]).parent / "stratified_metrics.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result, indent=2))
    print(f"Wrote {output_file}")
    return result


def create_stratified_arg_parser():
    # The predictions, the output file and the bootstrap options are those of bootstrap_ci
    parser = create_arg_parser()
    parser.description = "ROC-AUC and PR-AUC by age group, gender and race, with bootstrap intervals"
    parser.add_argument(
        "--demographics",
        nargs="+",
        required=True,
        help="Parquet files or folders (searched recursively) with subject_id or person_id, optionally "
        "prediction_time, and the columns to stratify by",
    )
    parser.add_argument("--age_column", default="age_at_index", help="The age in years")
    parser.add_argument(
        "--age_bins",
        nargs="+",
        type=int,
        default=[18, 45, 65],
        help="The lower bounds of the age groups after the first: 0-17, 18-44, 45-64 and 65+ by default",
    )
    parser.add_argument(
        "--group_columns",
        nargs="+",
        default=["gender_concept_id", "race_concept_id"],
        help="The other columns to stratify by",
    )
    parser.add_argument(
        "--vocab_dir",
        help="Folder with the OMOP concept table (concept/*.parquet): the groups are then named by concept_name "
        "instead of the concept id (optional)",
    )
    return parser


if __name__ == "__main__":
    main(create_stratified_arg_parser().parse_args())
