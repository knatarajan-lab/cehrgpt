import unittest
from datetime import datetime

import polars as pl

from cehrgpt.tools.linear_prob.stratified_metrics import (
    add_age_group,
    add_concept_names,
    join_demographics,
    stratified_metrics,
)


class TestStratifiedMetrics(unittest.TestCase):
    def test_groups_of_the_joined_predictions(self):
        times = [datetime(2020, 1, day) for day in (1, 2, 3, 4, 5, 6)]
        predictions = pl.DataFrame(
            {
                "subject_id": [1, 1, 2, 3, 4, 5],
                "prediction_time": times,
                "boolean_value": [True, False, True, False, True, False],
                "predicted_boolean_probability": [0.9, 0.2, 0.4, 0.6, 0.8, 0.1],
            }
        )
        # Subject 1 ages from 44.9 to 45 between its two samples, the sample of subject 2 was extracted twice,
        # and subject 5 has no demographics
        demographics = pl.DataFrame(
            {
                "subject_id": pl.Series([1, 1, 2, 2, 3, 4], dtype=pl.Int32),
                "prediction_time": pl.Series(times[:3] + times[2:5]).cast(pl.Datetime("ns")),
                "age_at_index": [44.9, 45.0, 17.0, 17.0, 64.5, 65.0],
                "gender_concept_id": [8507, 8507, 8532, 8532, 8532, 8507],
            }
        )
        df = add_age_group(join_demographics(predictions, demographics), "age_at_index", [18, 45, 65])
        df = add_concept_names(df, ["gender_concept_id"])
        self.assertEqual(len(df), len(predictions))
        self.assertEqual(df["age_group"].to_list(), ["18-44", "45-64", "0-17", "45-64", "65+", None])

        result = stratified_metrics(df, ["age_group", "gender_concept_id"], n_boot=20, n_jobs=1)
        self.assertEqual(result["age_group"]["45-64"], {"n_labels": 2, "n_patients": 2, "prevalence": 0.0})
        self.assertEqual(list(result["gender_concept_id"]), ["FEMALE", "MALE"])
        # MALE (8507): labels 1, 0, 1 with scores 0.9, 0.2, 0.8, which rank every positive above the negative
        self.assertEqual(result["gender_concept_id"]["MALE"]["roc_auc"], 1.0)
        # FEMALE (8532): label 1 scored 0.4 and label 0 scored 0.6
        self.assertEqual(result["gender_concept_id"]["FEMALE"]["roc_auc"], 0.0)
        self.assertEqual(result["gender_concept_id"]["MALE"]["n_patients"], 2)


if __name__ == "__main__":
    unittest.main()
