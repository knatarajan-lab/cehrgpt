import unittest

import pandas as pd

from build_cohort import build_cohort


class BuildCohortTest(unittest.TestCase):
    def test_rows_at_2015(self):
        # person_id, split, dx_date, birth year, eligible, last record before 2015
        patients = pd.DataFrame(
            [
                (1, "train", "2014-06-01", 1960, True, "2014-05-30"),  # case
                (2, "train", None, 1960, True, "2014-09-15 10:30"),  # control
                (3, "validation", "2017-03-01", 1960, True, "2014-12-31"),  # diagnosed after T: control
                (4, "test", "2016-06-01", 1960, True, "2014-05-01"),  # scored, diagnosed 17 months later
                (5, "test", None, 1960, True, "2010-01-01"),  # scored, never diagnosed
                (6, "test", "2013-01-01", 1960, True, "2012-12-31"),  # held out and diagnosed by T
                (7, "test", None, 2000, True, "2014-05-01"),  # 14 years old at T
                (8, "train", None, 1960, True, None),  # no record before T
                (9, "train", "2014-06-01", 1960, False, "2014-05-30"),  # case that is not eligible
            ],
            columns=["person_id", "split", "dx_date", "birth_year", "eligible", "last_record"],
        )
        for column in ("dx_date", "last_record"):
            patients[column] = pd.to_datetime(patients[column], format="mixed")
        patients["birth_datetime"] = pd.to_datetime(patients.pop("birth_year"), format="%Y")

        def rows(**kwargs):
            cohort = build_cohort(patients, 2015, **kwargs)
            return {r.person_id: (str(r.index_date.date()), r.label) for r in cohort.itertuples()}

        expected = {
            1: ("2013-06-01", 1),
            2: ("2011-09-15", 0),
            3: ("2011-12-31", 0),
            4: ("2015-01-01", 1),
            5: ("2015-01-01", 0),
        }
        self.assertEqual(rows(), expected)
        self.assertEqual(rows(followup_years=1), {**expected, 4: ("2015-01-01", 0)})


if __name__ == "__main__":
    unittest.main()
