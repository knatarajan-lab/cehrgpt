"""
Run the deployment-style evaluation end to end: the cohorts at each T, the CEHR-GPT features, the probes and
the metrics by follow-up window, all under --output_dir (cohorts/, features/, deployment_results.csv).

Options that this script does not know are passed on to compute_cehrgpt_features. A year whose probe has its
metrics is skipped, so a run that stopped can be started again.

Usage:
    python deployment_evaluation/run.py --cohort_csv <snapshot_h1>/cohort.csv \
        --tokenized_full_dataset_path <tokenized> --dataset_prepared_path <prepared> --model_path <model> \
        --output_dir <output> --years 2015 2017 2019 \
        --sample_packing --max_tokens_per_batch 16384 --per_device_eval_batch_size 32 \
        --preprocessing_num_workers 4 --torch_dtype bfloat16 --gpu_ids all
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINEAR_PROB = "cehrgpt.tools.linear_prob"


def run(*command) -> None:
    command = [sys.executable, "-u", *map(str, command)]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def main(args, extraction_args):
    output_dir = Path(args.output_dir)
    cohorts, tokenized = output_dir / "cohorts", args.tokenized_full_dataset_path
    if not all((cohorts / f"T{year}" / "cohort.parquet").exists() for year in args.years):
        run(
            HERE / "build_cohort.py",
            *("--cohort_csv", args.cohort_csv, "--tokenized_full_dataset_path", tokenized),
            *("--output_dir", cohorts, "--years", *args.years),
        )
    for year in args.years:
        cohort, features = cohorts / f"T{year}", output_dir / "features" / f"T{year}"
        if (features / "logistic" / "metrics.json").exists():
            print(f"T{year}: the probe has its metrics, skipped")
            continue
        run(
            *("-m", f"{LINEAR_PROB}.compute_cehrgpt_features"),
            *("--data_folder", cohort, "--cohort_folder", cohort, "--tokenized_full_dataset_path", tokenized),
            *("--dataset_prepared_path", args.dataset_prepared_path, "--output_dir", features),
            *("--model_name_or_path", args.model_path, "--tokenizer_name_or_path", args.model_path),
            *extraction_args,
        )
        run(
            *("-m", f"{LINEAR_PROB}.train_with_cehrgpt_features"),
            *("--features_data_dir", features, "--output_dir", features),
        )
    run(
        HERE / "evaluate.py",
        *("--cohorts_dir", cohorts, "--features_dir", output_dir / "features"),
        *("--output_file", output_dir / "deployment_results.csv"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deployment-style evaluation of CEHR-GPT embeddings")
    parser.add_argument("--cohort_csv", required=True, help="cohort.csv of the snapshot folder")
    parser.add_argument("--tokenized_full_dataset_path", required=True)
    parser.add_argument("--dataset_prepared_path", required=True)
    parser.add_argument("--model_path", required=True, help="The pretrained CEHR-GPT model and tokenizer")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--years", nargs="+", required=True, help="T is January 1 of these years")
    main(*parser.parse_known_args())
