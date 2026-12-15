import unittest

import torch

from cehrgpt.generation.backcast import (
    HoldBackEndLogitsProcessor,
    Lookback,
    MaxLookbackStoppingCriteria,
    backcast,
    build_backcast_prompt,
    create_days_per_token,
)
from cehrgpt.models.config import CEHRGPTConfig
from cehrgpt.models.hf_cehrgpt import CEHRGPT2LMHeadModel
from tests.unit_tests.data.reverse_sequence_test import (
    TOKEN_IDS,
    VOCAB,
    FakeTokenizer,
    make_example,
)


def make_model():
    torch.manual_seed(0)
    config = CEHRGPTConfig(
        vocab_size=len(VOCAB),
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
        bos_token_id=TOKEN_IDS["[END]"],
        eos_token_id=TOKEN_IDS["[END]"],
        pad_token_id=TOKEN_IDS["[PAD]"],
        include_values=False,
        use_sub_time_tokenization=False,
        include_ttv_prediction=False,
        include_motor_time_to_event=False,
        reverse_sequence=True,
    )
    return CEHRGPT2LMHeadModel(config).eval()


def ids(*tokens):
    return torch.tensor([[TOKEN_IDS[t] for t in tokens]])


class BackcastTest(unittest.TestCase):

    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.days_per_token = create_days_per_token(self.tokenizer)

    def test_prompt_is_the_reversed_record_without_end(self):
        prompt = build_backcast_prompt(make_example(), self.tokenizer, 32)
        self.assertEqual(
            self.tokenizer.decode(prompt["input_ids"]),
            ["year:2001", "age:31", "8507", "8527"]
            + ["[VE]", "201826", "9202", "[VS]", "D7"]
            + ["[VE]", "3004249", "320128", "9202", "[VS]"],
        )
        # The generation continues from the age at the earliest token
        self.assertEqual(prompt["ages"][-1], 30)

    def test_prompt_that_does_not_fit_keeps_the_earliest_visit(self):
        for _ in range(10):
            prompt = build_backcast_prompt(make_example(), self.tokenizer, 11)
            self.assertEqual(
                self.tokenizer.decode(prompt["input_ids"]),
                ["year:2000", "age:30", "8507", "8527"]
                + ["[VE]", "3004249", "320128", "9202", "[VS]"],
            )

    def test_end_is_held_back_until_the_minimum_lookback(self):
        end = TOKEN_IDS["[END]"]
        processor = HoldBackEndLogitsProcessor(
            Lookback(self.days_per_token, prompt_length=1), end, min_lookback_days=365
        )
        scores = torch.zeros(1, len(VOCAB))
        self.assertEqual(processor(ids("[VS]", "D7"), scores)[0, end], -float("inf"))
        self.assertEqual(processor(ids("[VS]", "D7", "D400"), scores)[0, end], 0.0)

    def test_generation_stops_at_the_maximum_lookback(self):
        criteria = MaxLookbackStoppingCriteria(
            Lookback(self.days_per_token, prompt_length=1), max_lookback_days=400
        )
        sequences = torch.cat([ids("D400", "D7", "9202"), ids("[VS]", "D400", "D7")])
        # The prompt token D400 does not count
        self.assertEqual(criteria(sequences, None).tolist(), [False, True])

    def test_ages_count_down_from_the_earliest_prompt_token(self):
        model = make_model()
        seen = []
        original = model.prepare_inputs_for_generation

        def recording(input_ids, cehrgpt_tokenizer, **kwargs):
            seen.append((input_ids.clone(), kwargs["ages"].clone()))
            return original(input_ids, cehrgpt_tokenizer, **kwargs)

        model.prepare_inputs_for_generation = recording
        torch.manual_seed(1)
        backcast(
            model,
            self.tokenizer,
            make_example(),
            min_lookback_days=1e6,
            max_lookback_days=1e6,
            num_samples=4,
            max_new_tokens=30,
        )
        input_ids, ages = seen[-1]
        prompt_length = 14
        days = self.days_per_token[input_ids[:, prompt_length:]]
        # A time token keeps the age of the later visit, the tokens after it are younger
        days_before = torch.cumsum(days, dim=1) - days
        expected = torch.clamp(30 - days_before // 365, min=0).long()
        torch.testing.assert_close(ages[:, prompt_length:].long(), expected)
        self.assertLess(ages[:, -1].min().item(), 30)


if __name__ == "__main__":
    unittest.main()
