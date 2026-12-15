import unittest
from datetime import datetime, timezone

import numpy as np

from cehrgpt.data.cehrgpt_data_processor import CehrGptDataProcessor

VOCAB = [
    "[PAD]",
    "[END]",
    "[VS]",
    "[VE]",
    "year:2000",
    "year:2001",
    "age:30",
    "age:31",
    "8507",
    "8527",
    "9202",
    "D7",
    "D400",
    "320128",
    "3004249",
    "201826",
]
TOKEN_IDS = {token: i for i, token in enumerate(VOCAB)}


class FakeTokenizer:
    """The part of CehrGptTokenizer that the data processor and backcasting rely on."""

    pad_token_id = TOKEN_IDS["[PAD]"]
    end_token_id = TOKEN_IDS["[END]"]
    vs_token_id = TOKEN_IDS["[VS]"]
    ve_token_id = TOKEN_IDS["[VE]"]
    linear_token_id = None
    pad_value_token_id = 0
    vocab_size = len(VOCAB)
    lab_token_ids = []

    def get_vocab(self):
        return TOKEN_IDS

    def encode(self, concept_ids, **kwargs):
        return [TOKEN_IDS[c] for c in concept_ids]

    def decode(self, token_ids, skip_special_tokens=True, **kwargs):
        return [VOCAB[int(i)] for i in token_ids]


FIRST_VISIT = datetime(2000, 12, 28, tzinfo=timezone.utc).timestamp()
SECOND_VISIT = datetime(2001, 1, 4, tzinfo=timezone.utc).timestamp()


def make_example():
    """Two visits, in 2000 at age 30 and in 2001 at age 31. The lab 3004249 has the value 5."""
    concept_ids = (
        ["year:2000", "age:30", "8507", "8527"]
        + ["[VS]", "9202", "320128", "3004249", "[VE]", "D7"]
        + ["[VS]", "9202", "201826", "[VE]"]
    )
    values = [0] * len(concept_ids)
    values[7] = 5
    return {
        "input_ids": [TOKEN_IDS[c] for c in concept_ids],
        "ages": [30] * 9 + [31] * 5,
        "epoch_times": [FIRST_VISIT] * 9 + [SECOND_VISIT] * 5,
        "value_indicators": [v > 0 for v in values],
        "values": values,
    }


class ReverseSequenceProcessorTest(unittest.TestCase):

    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.processor = CehrGptDataProcessor(
            tokenizer=self.tokenizer,
            max_length=64,
            include_values=True,
            reverse_sequence=True,
        )

    def test_complete_record(self):
        backward = self.processor.transform(make_example())
        tokens = self.tokenizer.decode(backward["input_ids"])
        # The prompt of the latest visit, the clinical tokens flipped, then [END]
        self.assertEqual(
            tokens,
            ["year:2001", "age:31", "8507", "8527"]
            + ["[VE]", "201826", "9202", "[VS]", "D7"]
            + ["[VE]", "3004249", "320128", "9202", "[VS]"]
            + ["[END]"],
        )
        self.assertEqual(backward["ages"].tolist(), [31] * 9 + [30] * 6)
        self.assertEqual(
            backward["epoch_times"].tolist(),
            [np.float32(SECOND_VISIT)] * 9 + [np.float32(FIRST_VISIT)] * 6,
        )
        # The value stays on its concept
        self.assertEqual(np.where(backward["value_indicators"])[0].tolist(), [10])
        self.assertEqual(backward["values"][10], 5)

    def test_slice_from_the_middle_of_the_record_has_no_end(self):
        record = make_example()
        record["concept_ids"] = self.tokenizer.decode(record["input_ids"])
        prompt = record["concept_ids"][:4]
        # The second visit alone, which is what the random slice produces
        record = self.processor.update_inputs_based_on_indexes(record, 10, 14)
        backward = self.processor.reverse_token_order(record, prompt)
        self.assertEqual(
            self.tokenizer.decode(backward["input_ids"]),
            ["year:2001", "age:31", "8507", "8527", "[VE]", "201826", "9202", "[VS]"],
        )


if __name__ == "__main__":
    unittest.main()
