"""
Backcasting: generate the history that comes before an observed patient record.

This needs a CEHR-GPT that was pretrained with reverse_sequence. Such a model reads a record from
its latest token to its earliest, so continuing a reversed record generates what came before it.

The model ends a sequence with [END] where it believes the record starts. Real records start when
the patient enters the database, not when their history starts, so [END] is held back until
min_lookback_days of history are generated. Generation stops at max_lookback_days.
"""

import dataclasses
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from transformers import (
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)

from cehrgpt.data.cehrgpt_data_processor import (
    CehrGptDataProcessor,
    has_demographic_prompt,
)
from cehrgpt.gpt_utils import (
    DEMOGRAPHIC_PROMPT_SIZE,
    extract_time_interval_in_days,
    is_att_token,
)
from cehrgpt.models.hf_cehrgpt import CEHRGPT2LMHeadModel
from cehrgpt.models.tokenization_hf_cehrgpt import CehrGptTokenizer


def create_days_per_token(tokenizer: CehrGptTokenizer) -> torch.Tensor:
    """Return the number of days that each token of the vocabulary spans, zero if it is not a time token."""
    days_per_token = torch.zeros(tokenizer.vocab_size, dtype=torch.float32)
    for token, token_id in tokenizer.get_vocab().items():
        if is_att_token(token):
            try:
                days_per_token[token_id] = float(extract_time_interval_in_days(token))
            except (ValueError, AttributeError):
                continue
    return days_per_token


class Lookback:
    """Measure how far back in time the tokens generated after the prompt reach."""

    def __init__(self, days_per_token: torch.Tensor, prompt_length: int):
        self.days_per_token = days_per_token
        self.prompt_length = prompt_length

    def days(self, input_ids: torch.LongTensor) -> torch.Tensor:
        generated = input_ids[:, self.prompt_length :]
        return self.days_per_token.to(input_ids.device)[generated].sum(dim=-1)


class HoldBackEndLogitsProcessor(LogitsProcessor):
    """Forbid [END] until the generated history reaches back min_lookback_days."""

    def __init__(self, lookback: Lookback, end_token_id: int, min_lookback_days: float):
        self.lookback = lookback
        self.end_token_id = end_token_id
        self.min_lookback_days = min_lookback_days

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        too_early = self.lookback.days(input_ids) < self.min_lookback_days
        scores = scores.clone()
        scores[too_early, self.end_token_id] = -float("inf")
        return scores


class MaxLookbackStoppingCriteria(StoppingCriteria):
    """Stop a sequence once the generated history reaches back max_lookback_days."""

    def __init__(self, lookback: Lookback, max_lookback_days: float):
        self.lookback = lookback
        self.max_lookback_days = max_lookback_days

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs
    ) -> torch.BoolTensor:
        return self.lookback.days(input_ids) >= self.max_lookback_days


def build_backcast_prompt(
    record: Dict[str, Any],
    tokenizer: CehrGptTokenizer,
    max_prompt_length: int,
    include_values: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Turn an observed record into the prompt of a reversed model.

    The prompt is the demographic prompt at the end of the record, followed by the record from its
    latest token to its earliest. A record that does not fit keeps its earliest visits, because
    those are the ones next to the history to generate.

    :param record: a tokenized record in forward order, with input_ids, ages and epoch_times, and
        with value_indicators and values when include_values is set.
    :param max_prompt_length: the maximum number of tokens in the prompt
    """
    processor = CehrGptDataProcessor(
        tokenizer=tokenizer,
        # The processor reserves one position for [END], which is removed below
        max_length=max_prompt_length + 1,
        include_values=include_values,
        reverse_sequence=True,
        # Always keep the start of the record
        random_slice_probability=0.0,
    )
    keys = ["input_ids", "ages", "epoch_times"]
    if include_values:
        keys += ["value_indicators", "values"]
    prompt = processor.transform({key: list(record[key]) for key in keys})

    prompt_tokens = tokenizer.decode(
        prompt["input_ids"][:DEMOGRAPHIC_PROMPT_SIZE].tolist(),
        skip_special_tokens=False,
    )
    if not has_demographic_prompt(prompt_tokens):
        raise ValueError(
            "The record must start with a demographic prompt, year, age, gender and race. "
            f"The reversed record starts with {prompt_tokens}"
        )
    # [END] says there is no earlier history, which is exactly what is to be generated
    if prompt["input_ids"][-1] == tokenizer.end_token_id:
        prompt = {key: prompt[key][:-1] for key in keys}
    return {key: prompt[key] for key in keys}


@dataclasses.dataclass
class BackcastOutput:
    # The prompt, in the order that the model reads it, from the latest token to the earliest
    prompt: List[str]
    # The generated history of each sample, in chronological order
    histories: List[List[str]]
    # The generated value of each token of each history, None when the model has no values
    history_values: Optional[List[List[str]]]
    # Whether the token of a history carries a value
    history_value_indicators: Optional[List[List[bool]]]
    # How many days each history reaches back from the earliest token of the prompt
    lookback_days: List[float]
    # Whether the model ended the history on its own, as opposed to running out of look-back or tokens
    ended: List[bool]


def backcast(
    model: CEHRGPT2LMHeadModel,
    tokenizer: CehrGptTokenizer,
    record: Dict[str, Any],
    min_lookback_days: float,
    max_lookback_days: float,
    num_samples: int = 1,
    max_new_tokens: Optional[int] = None,
    top_p: float = 1.0,
    top_k: int = 0,
    temperature: float = 1.0,
    device: Any = "cpu",
) -> BackcastOutput:
    """
    Sample num_samples histories that come before an observed record.

    :param record: a tokenized record in forward order, see build_backcast_prompt
    :param min_lookback_days: the model cannot end a history before it reaches back this far
    :param max_lookback_days: a history stops once it reaches back this far
    :param max_new_tokens: the maximum number of tokens to generate. By default half of the context
        window is kept for the prompt, and the generation fills the rest
    """
    if not model.config.reverse_sequence:
        raise ValueError(
            "Backcasting requires a model that was pretrained with reverse_sequence"
        )
    if min_lookback_days > max_lookback_days:
        raise ValueError(
            f"min_lookback_days {min_lookback_days} is larger than max_lookback_days {max_lookback_days}"
        )

    context_window = model.config.n_positions
    if max_new_tokens is None:
        max_new_tokens = context_window // 2
    max_prompt_length = context_window - max_new_tokens
    if max_prompt_length <= DEMOGRAPHIC_PROMPT_SIZE:
        raise ValueError(
            f"max_new_tokens {max_new_tokens} leaves no room for a prompt in a context window of {context_window}"
        )

    include_values = bool(model.config.include_values)
    prompt = build_backcast_prompt(
        record, tokenizer, max_prompt_length, include_values=include_values
    )
    prompt_length = len(prompt["input_ids"])

    def batch(key, dtype):
        return (
            torch.as_tensor(prompt[key], dtype=dtype)
            .unsqueeze(0)
            .repeat(num_samples, 1)
            .to(device)
        )

    lookback = Lookback(create_days_per_token(tokenizer), prompt_length)
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        bos_token_id=tokenizer.end_token_id,
        eos_token_id=tokenizer.end_token_id,
        pad_token_id=tokenizer.pad_token_id,
        # [PAD] marks the positions after a finished history, the model must not generate it
        suppress_tokens=[tokenizer.pad_token_id],
        do_sample=True,
        use_cache=True,
        return_dict_in_generate=True,
        renormalize_logits=True,
    )
    with torch.no_grad():
        results = model.generate(
            inputs=batch("input_ids", torch.long),
            ages=batch("ages", torch.long),
            values=batch("values", torch.long) if include_values else None,
            value_indicators=(
                batch("value_indicators", torch.bool) if include_values else None
            ),
            generation_config=generation_config,
            logits_processor=LogitsProcessorList(
                [
                    HoldBackEndLogitsProcessor(
                        lookback, tokenizer.end_token_id, min_lookback_days
                    )
                ]
            ),
            stopping_criteria=StoppingCriteriaList(
                [MaxLookbackStoppingCriteria(lookback, max_lookback_days)]
            ),
            cehrgpt_tokenizer=tokenizer,
        )

    histories = []
    history_values = [] if include_values else None
    history_value_indicators = [] if include_values else None
    ended = []
    for i, sequence in enumerate(results.sequences.cpu()):
        generated = sequence[prompt_length:]
        # A finished sequence is padded, and [END] is not part of the history
        keep = (generated != tokenizer.pad_token_id) & (
            generated != tokenizer.end_token_id
        )
        ended.append(bool((generated == tokenizer.end_token_id).any()))
        # The model generates from the latest token to the earliest
        histories.append(
            tokenizer.decode(generated[keep].tolist(), skip_special_tokens=False)[::-1]
            if keep.any()
            else []
        )
        if include_values:
            generated_values = results.sequence_vals[i].cpu()[prompt_length:][keep]
            generated_indicators = results.sequence_val_masks[i].cpu()[prompt_length:][
                keep
            ]
            history_values.append(
                tokenizer.decode_value(
                    generated_values.tolist(), skip_special_tokens=False
                )[::-1]
                if keep.any()
                else []
            )
            history_value_indicators.append(generated_indicators.tolist()[::-1])

    return BackcastOutput(
        prompt=tokenizer.decode(
            prompt["input_ids"].tolist(), skip_special_tokens=False
        ),
        histories=histories,
        history_values=history_values,
        history_value_indicators=history_value_indicators,
        lookback_days=lookback.days(results.sequences.cpu()).tolist(),
        ended=ended,
    )
