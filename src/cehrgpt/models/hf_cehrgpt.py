import math
import warnings
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as f
from torch import nn
from torch.distributions import Gamma
from torch.nn import CrossEntropyLoss
from transformers import GenerationConfig, PretrainedConfig, PreTrainedModel
from transformers.activations import gelu_new
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.pytorch_utils import Conv1D
from transformers.utils import is_flash_attn_2_available, logging
from transformers.utils.model_parallel_utils import assert_device_map, get_device_map

logger = logging.get_logger(__name__)

from cehrbert.models.hf_models.hf_cehrbert import TimeEmbeddingLayer

from cehrgpt.gpt_utils import (
    construct_age_sequence,
    encode_demographics,
    extract_time_interval_in_days,
    is_att_token,
    multiple_of_10,
)
from cehrgpt.models.activations import RMSNorm
from cehrgpt.models.config import CEHRGPTConfig
from cehrgpt.models.gpt2 import (
    GPT2Block,
    HAS_XFORMERS,
    StaticKeyValueCache,
    is_sample_pack,
    reuse_unpad_data_during_forward,
)
from cehrgpt.models.hf_modeling_outputs import (
    CehrGptCausalLMOutput,
    CehrGptGenerateDecoderOnlyOutput,
    CehrGptOutputWithPast,
    CehrGptSequenceClassifierOutput,
)
from cehrgpt.models.linear_prob import LinearProbBlock
from cehrgpt.models.qwen2 import Qwen2Block
from cehrgpt.open_vocab.head import OpenVocabularyHead, open_vocab_nll_loss

logger = logging.get_logger(__name__)


def replace_nonfinite_loss(
    loss: torch.Tensor, name: str, anchor_parameters: Iterable[nn.Parameter]
) -> torch.Tensor:
    """
    Return `loss` unchanged if it is finite, else log a warning and return an exact 0.0.

    The replacement is the anchor parameters (NaN/inf mapped to finite values) multiplied by
    0 rather than a bare constant: it keeps them in the autograd graph, so DDP does not flag
    them as unused, and it back-propagates an exactly-zero gradient instead of NaN.
    """
    if torch.isfinite(loss).all():
        return loss
    logger.warning(
        "Non-finite %s (%s); replacing it with 0.0 for this step.", name, loss.item()
    )
    anchor = sum(
        torch.nan_to_num(p).sum().to(loss.device) for p in anchor_parameters
    )
    return (anchor * 0.0).to(loss.dtype)


def extract_features_from_packed_sequence(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    max_index = attention_mask.nonzero(as_tuple=False).flatten()[-1]
    padded_attention_mask = f.pad(attention_mask[:, : max_index + 1], (0, 1))
    feature_indices = torch.nonzero(padded_attention_mask == 0)[:, 1] - 1
    return hidden_state[:, feature_indices]


def create_sample_packing_attention_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Create a block-diagonal attention mask for packed sequences within a batch.

    Args:
        attention_mask (torch.Tensor): (batch_size, seq_len) binary mask where 1 = token, 0 = padding

    Returns:
        torch.Tensor: (batch_size, seq_len, seq_len) attention mask where entries are 1 if tokens
                      can attend to each other (within same packed segment), 0 otherwise.
    """
    # Step 1: Identify segments within each sample
    cumsum_mask = (attention_mask == 0).cumsum(dim=-1)
    segment_ids = cumsum_mask * attention_mask  # zeros remain zero

    # Step 2: Compare segment IDs pairwise per batch element
    # Shape: (batch_size, seq_len, seq_len)
    attn_matrix = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).int()

    # Step 3: Mask out padding tokens
    mask = attention_mask.unsqueeze(1) * attention_mask.unsqueeze(2)
    attn_matrix = attn_matrix * mask

    return attn_matrix


def build_local_attention_mask(
    input_ids: torch.Tensor,
    vs_token_id: int,
    n_prev_visits: int,
    attention_mask: Optional[torch.Tensor] = None,
    att_token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build a local causal attention mask based on visit boundaries.

    Each token may attend to tokens within the current visit and the previous
    ``n_prev_visits`` visits.  Demographic tokens (before the first [VS] in
    each sample) are always visible within the same sample.  ATT (time-interval)
    tokens at any position are also always visible within the same sample so that
    every token retains temporal context regardless of window size.

    When ``attention_mask`` is provided and the batch is sample-packed (i.e.
    contains interleaved zeros), visit indices are computed per-segment so
    that [VS] tokens from one packed sample do not affect the window of another.

    Args:
        input_ids: (B, L) token IDs.
        vs_token_id: Integer ID of the [VS] / VS token.
        n_prev_visits: Number of prior visits to include in the attention window.
        attention_mask: Optional (B, L) binary mask (1 = real token, 0 = padding).
            Required for correct behaviour with sample-packed batches.
        att_token_ids: Optional 1-D tensor of integer IDs for ATT (time-interval)
            tokens (e.g. D7, W2, i-D3).  When provided, key positions that hold
            an ATT token are always visible to any later token in the same sample,
            regardless of the visit window.

    Returns:
        Float additive mask of shape (B, 1, L, L) where 0.0 means "attend" and
        ``torch.finfo(float32).min`` means "mask out".  Add this directly to the
        existing causal attention bias before softmax.
    """
    B, L = input_ids.shape
    device = input_ids.device

    vs_cumsum = (input_ids == vs_token_id).cumsum(dim=-1)  # (B, L)

    segment_ids = None  # set only for sample-packed batches
    if attention_mask is not None and is_sample_pack(attention_mask):
        # Compute a per-segment visit index that resets at each packed-sample boundary.
        # A segment starts where a real token (mask=1) follows a padding token (mask=0).
        is_seg_start = attention_mask.bool().clone()          # (B, L)
        is_seg_start[:, 1:] &= ~attention_mask[:, :-1].bool()

        # At each segment start (except position 0), record the vs_cumsum accumulated
        # by all previous segments so we can subtract it out.
        seg_offset = torch.zeros_like(vs_cumsum)              # (B, L)
        seg_offset[:, 1:] = torch.where(
            is_seg_start[:, 1:],
            vs_cumsum[:, :-1],
            seg_offset[:, :L - 1],
        )
        # Forward-fill the offset within each segment via cummax (offsets are
        # non-decreasing because vs_cumsum is non-decreasing).
        # cummax is not supported on MPS; fall back to CPU for that device.
        if device.type == "mps":
            seg_offset = seg_offset.cpu().cummax(dim=-1).values.to(device)
        else:
            seg_offset = seg_offset.cummax(dim=-1).values          # (B, L)
        visit_idx = vs_cumsum - seg_offset                    # (B, L) — resets per segment

        # Segment IDs: used to restrict the "demographics always visible" rule
        # to the same packed sample (not across sample boundaries).
        segment_ids = is_seg_start.int().cumsum(dim=-1)       # (B, L) — 1-indexed per segment
    else:
        visit_idx = vs_cumsum                                 # (B, L)

    vi = visit_idx.unsqueeze(2)  # (B, L, 1)  — query visit index
    vj = visit_idx.unsqueeze(1)  # (B, 1, L)  — key visit index
    causal = torch.ones(L, L, dtype=torch.bool, device=device).tril()  # (L, L)

    # (B, 1, L) — True where a key position holds an ATT token; always visible.
    if att_token_ids is not None and att_token_ids.numel() > 0:
        is_att_j = torch.isin(input_ids, att_token_ids).unsqueeze(1)  # (B, 1, L)
    else:
        is_att_j = None

    # Demographics (visit_idx == 0) and ATT tokens are always visible, and the
    # visit window must stay within the same packed sample.
    if segment_ids is not None:
        same_seg = segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)  # (B, L, L)
        is_demographics = (vj == 0) & same_seg
        is_always_visible = is_demographics
        if is_att_j is not None:
            is_always_visible = is_always_visible | (is_att_j & same_seg)
        in_window = is_always_visible | ((vj >= vi - n_prev_visits) & same_seg)
    else:
        in_window = (vj == 0) | (vj >= vi - n_prev_visits)
        if is_att_j is not None:
            in_window = in_window | is_att_j

    allowed = causal.unsqueeze(0) & in_window                  # (B, L, L)
    additive = input_ids.new_zeros(B, L, L, dtype=torch.float32)
    additive[~allowed] = torch.finfo(torch.float32).min

    additive = additive.unsqueeze(1)  # (B, 1, L, L)

    # Mask out padding key positions so flash_attn_func (which receives this
    # as attn_bias without unpadding) does not attend to padding tokens.
    if attention_mask is not None:
        padding_key = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        additive = additive.masked_fill(padding_key, torch.finfo(torch.float32).min)

    return additive


def _build_local_mask_from_config(
    config,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build a visit-local additive mask (B, 1, L, L) using config-level settings.

    Reads ``vs_token_id``, ``local_attention_n_prev_visits``, and
    ``att_token_ids`` from *config* and delegates to
    :func:`build_local_attention_mask`.  Centralises the repeated boilerplate
    present wherever the local mask is constructed from config fields.
    """
    att_ids = getattr(config, "att_token_ids", None)
    att_ids_tensor = (
        torch.tensor(att_ids, dtype=input_ids.dtype, device=input_ids.device)
        if att_ids
        else None
    )
    return build_local_attention_mask(
        input_ids,
        config.vs_token_id,
        getattr(config, "local_attention_n_prev_visits", 5),
        attention_mask=attention_mask,
        att_token_ids=att_ids_tensor,
    )  # (B, 1, L, L) float32


def _effective_compute_dtype(fallback: torch.dtype) -> torch.dtype:
    """Return the active autocast dtype when AMP is enabled, else ``fallback``.

    xformers requires the attn_bias dtype to match the query dtype.  Under
    bfloat16 AMP the model parameters (and therefore ``self.dtype`` /
    ``hidden_states.dtype``) stay float32, but matmul outputs (queries, keys,
    values) are cast to bfloat16.  Building the mask with the autocast dtype
    avoids a dtype mismatch that would otherwise require a costly re-allocation
    inside every attention layer.
    """
    if torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return fallback


def _expand_local_mask_for_xformers(
    local_mask: torch.Tensor,
    num_heads: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Expand a (B, 1, Lq, Lk) local mask to (B, H, Lq, Lk) for xformers.

    Allocates a single contiguous buffer with the Lk dimension padded to a
    multiple of 8 (required by the xformers cutlass kernel), copies the mask
    in, then slices back to the original Lk so that ``stride(-2)`` is aligned
    while the visible shape is (B, H, Lq, Lk).
    """
    local_mask = local_mask.to(dtype)
    B, _, Lq, Lk = local_mask.shape
    pad_len = (-Lk) % 8
    if pad_len > 0:
        neg_inf = torch.finfo(dtype).min
        aligned = local_mask.new_full(
            (B, num_heads, Lq, Lk + pad_len), fill_value=neg_inf
        )
        aligned[:, :, :, :Lk] = local_mask.expand(-1, num_heads, -1, -1)
        return aligned[:, :, :, :Lk]  # stride(-2) = Lk + pad_len (aligned)
    else:
        return local_mask.expand(-1, num_heads, -1, -1).contiguous()


def _align_local_mask_for_xformers(
    local_mask: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Align a (B, 1, Lq, Lk) local mask for xformers without expanding heads.

    xformers broadcasts the head dimension from 1 to H internally, so there is
    no need to materialise a full (B, H, Lq, Lk) tensor — keeping (B, 1, Lq, Lk)
    saves H× memory.  The only requirement is that stride(-2) % 8 == 0 for the
    xformers cutlass kernel, which is achieved by padding Lk to the next multiple
    of 8 and slicing back.
    """
    local_mask = local_mask.to(dtype)
    B, _, Lq, Lk = local_mask.shape
    pad_len = (-Lk) % 8
    if pad_len > 0:
        neg_inf = torch.finfo(dtype).min
        aligned = local_mask.new_full((B, 1, Lq, Lk + pad_len), fill_value=neg_inf)
        aligned[:, :, :, :Lk] = local_mask
        return aligned[:, :, :, :Lk]  # stride(-2) = Lk + pad_len (aligned)
    return local_mask.contiguous()


def bounded_exp2(exponent: torch.Tensor, max_exponent: Optional[float]) -> torch.Tensor:
    """
    Computes exp2(exponent), continuing linearly (with matching slope) above max_exponent.

    A single outlier exponent would otherwise make the loss and its gradient explode;
    below max_exponent the result is identical to torch.exp2.
    """
    if max_exponent is None:
        return torch.exp2(exponent)
    linear = 2.0**max_exponent * (1 + math.log(2) * (exponent - max_exponent))
    return torch.where(
        exponent >= max_exponent,
        linear,
        torch.exp2(exponent.clamp(max=max_exponent)),
    )


class MotorTaskHead(nn.Module):
    def __init__(
        self,
        input_dim,
        motor_tte_vocab_size,
        motor_num_time_pieces,
        task_prevalence_rates=None,
        eps=1e-6,
        pretrained_task_dim=None,
    ):
        super(MotorTaskHead, self).__init__()
        self.input_dim = input_dim
        self.motor_tte_vocab_size = motor_tte_vocab_size
        self.motor_num_time_pieces = motor_num_time_pieces
        self.final_layer = nn.Linear(input_dim, input_dim * motor_num_time_pieces)
        self.norm = RMSNorm(input_dim, eps)
        self.task_layer = nn.Linear(input_dim, motor_tte_vocab_size)
        # Initialise task_layer bias with log2(prevalence_rate) per task so the
        # model starts with calibrated log-hazard predictions (matching the
        # original MOTOR implementation) rather than zero for all tasks.
        self.task_prevalence_rates = task_prevalence_rates
        self.reset_task_bias()
        self.task_time_bias = nn.Parameter(
            torch.zeros(1, self.motor_num_time_pieces, motor_tte_vocab_size)
        )
        # With tie_motor_task_embeddings, the weight of a task that has a pretrained embedding is its projection
        self.task_proj = None
        if pretrained_task_dim:
            self.pretrained_task_embeddings = nn.Embedding(
                motor_tte_vocab_size, pretrained_task_dim
            )
            self.pretrained_task_embeddings.weight.requires_grad = False
            self.task_proj = nn.Linear(pretrained_task_dim, input_dim, bias=False)
            self.register_buffer(
                "task_is_pretrained", torch.zeros(motor_tte_vocab_size, dtype=torch.bool)
            )

    def set_pretrained_task_embeddings(self, task_ids, pretrained_embeddings):
        weight = self.pretrained_task_embeddings.weight
        weight.data[task_ids] = torch.tensor(
            np.asarray(pretrained_embeddings), dtype=weight.dtype, device=weight.device
        )
        self.task_is_pretrained[task_ids] = True

    def task_weights(self) -> torch.Tensor:
        """The weight of every task, (motor_tte_vocab_size, input_dim)."""
        weight = self.task_layer.weight
        if self.task_proj is None:
            return weight
        tied = self.task_proj(self.pretrained_task_embeddings.weight).to(weight.dtype)
        return torch.where(self.task_is_pretrained[:, None], tied, weight)

    def reset_task_bias(self):
        if self.task_prevalence_rates is not None:
            self.task_layer.bias.data.copy_(
                torch.log2(torch.tensor(self.task_prevalence_rates))
            )

    def forward(self, x):
        # Ensure scale is positive
        length = x.shape[0]
        # (num_visits_in_batch, motor_tte_vocab_size * motor_num_time_pieces)
        x = self.final_layer(x).reshape(
            length, self.motor_num_time_pieces, self.input_dim
        )
        x = self.norm(x)
        x = f.linear(x, self.task_weights(), self.task_layer.bias) + self.task_time_bias
        # lambda_p = f.softplus(x)

        # # Check for NaN values
        # if torch.isnan(lambda_p).any():
        #     logger.warning(f"NaN values found in scale_param. x: {x}")
        # # (num_visits_in_batch,  motor_num_time_pieces, motor_tte_vocab_size,)
        return x


class VisitTimeToEventHead(nn.Module):
    PARAM_MIN = 1e-3
    PARAM_MAX = 1e3

    def __init__(self, input_dim):
        super(VisitTimeToEventHead, self).__init__()
        self.linear1 = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2), gelu_new, nn.Linear(input_dim // 2, 1)
        )
        self.linear2 = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2), gelu_new, nn.Linear(input_dim // 2, 1)
        )

    def forward(self, x):
        # Compute in float32 and bound the Gamma parameters: softplus underflows to 0 (or
        # grows without limit) at the extremes, which makes the Gamma log-prob NaN/inf.
        lambda_param = f.softplus(self.linear1(x).float()).clamp(
            self.PARAM_MIN, self.PARAM_MAX
        )
        k_param = f.softplus(self.linear2(x).float()).clamp(
            self.PARAM_MIN, self.PARAM_MAX
        )
        # Check for NaN values
        if torch.isnan(lambda_param).any():
            logger.warning("NaN values found in scale_param.")
        if torch.isnan(k_param).any():
            logger.warning("NaN values found in k_param.")
        return lambda_param, k_param


class ConceptValueTransformationLayer(nn.Module):
    def __init__(self, embedding_size):
        super(ConceptValueTransformationLayer, self).__init__()
        self.embedding_size = embedding_size
        self.merge_value_transformation_layer = nn.Sequential(
            nn.Linear(
                2 * embedding_size, embedding_size
            )  # +1 for the concept_values concatenation
        )

    def forward(
        self,
        concept_embeddings: Optional[torch.FloatTensor],
        value_indicators: Optional[torch.BoolTensor] = None,
        value_embeddings: Optional[torch.FloatTensor] = None,
    ):
        value_indicators = value_indicators.unsqueeze(-1)

        # Concatenate concept_embeddings and concept_values
        concept_embeddings_with_val = torch.cat(
            [concept_embeddings, value_embeddings], dim=-1
        )

        # Transform concatenated embeddings back to embedding_size
        transformed_embeddings = self.merge_value_transformation_layer(
            concept_embeddings_with_val
        )

        # Apply mask using torch.where
        concept_embeddings = torch.where(
            value_indicators, transformed_embeddings, concept_embeddings
        )

        return concept_embeddings


class CEHRGPTPreTrainedModel(PreTrainedModel):
    """
    An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained.

    models.
    """

    config_class = CEHRGPTConfig
    base_model_prefix = "cehrgpt"
    is_parallelizable = True
    supports_gradient_checkpointing = True
    _no_split_modules = ["GPT2Block", "Qwen2Block"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    # SDPA is implemented by the qwen2 backbone only; resolve_attn_implementation
    # refuses to select it for the gpt2 backbone, whose attention always runs eager.
    _supports_sdpa = True

    def __init__(self, *inputs, **kwargs):
        super().__init__(*inputs, **kwargs)

    def _init_weights(self, module):
        """Initialize the weights."""
        # The open vocabulary head sets its own initial state (zero question weights, a low initial
        # hazard) which the GPT-2 scheme would overwrite
        if getattr(module, "keep_initialization", False):
            return
        if isinstance(module, (nn.Linear, Conv1D)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, MotorTaskHead):
            # Its linear layers were initialized before it, with a bias of zero
            module.reset_task_bias()

        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        #
        # "c_proj" covers the GPT-2 block (attention output and MLP output); "o_proj" and
        # "down_proj" are the corresponding residual-path projections in the Qwen2 block
        # and the Llama-style MLP, which would otherwise miss this scaling entirely.
        for name, p in module.named_parameters():
            if name in ("c_proj.weight", "o_proj.weight", "down_proj.weight"):
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                p.data.normal_(
                    mean=0.0,
                    std=(
                        self.config.initializer_range
                        / math.sqrt(2 * self.config.n_layer)
                    ),
                )

    def tie_weights(self):
        # We only want to tie weights when we DO NOT use use_pretrained_embeddings
        if (
            not getattr(self.config, "use_pretrained_embeddings", False)
            or self.config.tie_pretrained_embeddings
        ):
            super().tie_weights()
            # We want to tie the weights for value tokens regardless of the value of use_pretrained_embeddings
            if getattr(self.config, "tie_word_embeddings", True):
                output_value_embeddings = self.get_value_output_embeddings()
                if output_value_embeddings is not None:
                    self._tie_or_clone_weights(
                        output_value_embeddings, self.get_value_input_embeddings()
                    )

    def resize_token_embeddings(
        self,
        new_num_tokens: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
    ) -> nn.Embedding:
        if getattr(self.config, "use_pretrained_embeddings", False):
            base_model = getattr(self, self.base_model_prefix, self)
            if base_model is not self:
                old_embeddings = base_model.pretrained_wte[0]
                new_embeddings = self._get_resized_embeddings(
                    old_embeddings, new_num_tokens, pad_to_multiple_of
                )
                old_embeddings_requires_grad = old_embeddings.weight.requires_grad
                new_embeddings.requires_grad_(old_embeddings_requires_grad)
                base_model.pretrained_wte[0] = new_embeddings
            else:
                raise NotImplementedError
        return super().resize_token_embeddings(new_num_tokens, pad_to_multiple_of)

    def update_pretrained_embeddings(self, token_ids, pretrained_embeddings):
        if getattr(self.config, "use_pretrained_embeddings", False):
            new_pretrained_token_ids = []
            new_pretrained_embeddings = []
            for token_id, vector in zip(token_ids, pretrained_embeddings):
                if token_id not in self.config.pretrained_token_ids:
                    new_pretrained_token_ids.append(token_id)
                    new_pretrained_embeddings.append(vector)

            if new_pretrained_token_ids:
                self.pretrained_wte[0].weight.requires_grad = False
                self.pretrained_wte[0].weight[new_pretrained_token_ids] = torch.tensor(
                    np.asarray(new_pretrained_embeddings),
                    dtype=self.pretrained_wte[0].weight.dtype,
                    device=self.pretrained_wte[0].weight.device,
                )
                self.config.pretrained_token_ids.extend(new_pretrained_token_ids)

    def resize_value_embeddings(
        self,
        new_num_tokens: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
    ) -> Optional[nn.Embedding]:
        """
        Resizes value token embeddings matrix of the model if `new_num_tokens != config.value_vocab_size`.

        Takes care of tying weights embeddings afterwards if the model class has a `tie_weights()` method.

        Arguments:
            new_num_tokens (`int`, *optional*):
                The new number of tokens in the embedding matrix. Increasing the size will add newly initialized
                vectors at the end. Reducing the size will remove vectors from the end. If not provided or `None`, just
                returns a pointer to the input tokens `torch.nn.Embedding` module of the model without doing anything.
            pad_to_multiple_of (`int`, *optional*):
                If set will pad the embedding matrix to a multiple of the provided value.If `new_num_tokens` is set to
                `None` will just pad the embedding to a multiple of `pad_to_multiple_of`.

                This is especially useful to enable the use of Tensor Cores on NVIDIA hardware with compute capability
                `>= 7.5` (Volta), or on TPUs which benefit from having sequence lengths be a multiple of 128. For more
                details about this, or help on choosing the correct value for resizing, refer to this guide:
                https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#requirements-tc

        Return:
            `torch.nn.Embedding`: Pointer to the input tokens Embeddings Module of the model.
        """
        from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

        # If the model did not include values, we don't want to resize the value embeddings
        if not self.config.include_values:
            return None

        # check if the value vocab_size is less than the number of tokens
        # we need to resize the value_embeddings if necessary
        if self.config.value_vocab_size < new_num_tokens:
            # Update the embedding size
            old_value_embeddings = self.get_value_input_embeddings()
            new_value_embeddings = self._get_resized_embeddings(
                old_value_embeddings, new_num_tokens, pad_to_multiple_of
            )
            old_embeddings_requires_grad = old_value_embeddings.weight.requires_grad
            new_value_embeddings.requires_grad_(old_embeddings_requires_grad)
            self.set_value_input_embeddings(new_value_embeddings)
            is_quantized = (
                hasattr(self, "hf_quantizer") and self.hf_quantizer is not None
            )
            # Update new_num_tokens with the actual size of new_value_embeddings
            if pad_to_multiple_of is not None:
                if is_deepspeed_zero3_enabled() and not is_quantized:
                    import deepspeed

                    with deepspeed.zero.GatheredParameters(
                        new_value_embeddings.weight, modifier_rank=None
                    ):
                        new_num_tokens = new_value_embeddings.weight.shape[0]
                else:
                    new_num_tokens = new_value_embeddings.weight.shape[0]

            # make sure that lm head is resized as well
            if (
                self.get_value_output_embeddings() is not None
                and not self.config.tie_word_embeddings
            ):
                old_value_head = self.get_value_output_embeddings()
                new_value_head = self._get_resized_lm_head(
                    old_value_head, new_num_tokens
                )
                old_value_head_requires_grad = old_value_head.weight.requires_grad
                new_value_head.requires_grad_(old_value_head_requires_grad)
                self.set_value_output_embeddings(new_value_head)
            # Update base model and current model config
            self.config.value_vocab_size = (
                self.get_value_input_embeddings().weight.shape[0]
            )

        # Return the input value embeddings
        return self.get_value_input_embeddings()

    def get_value_input_embeddings(self) -> nn.Embedding:
        """
        Returns the model's input embeddings.

        Returns:
            `nn.Module`: A torch module mapping vocabulary to hidden states.
        """
        base_model = getattr(self, self.base_model_prefix, self)
        if base_model is not self:
            return base_model.get_value_input_embeddings()
        else:
            raise NotImplementedError

    def set_value_input_embeddings(self, value: nn.Embedding):
        """
        Set model's input embeddings.

        Args:
            value (`nn.Module`): A module mapping vocabulary to hidden states.
        """
        base_model = getattr(self, self.base_model_prefix, self)
        if base_model is not self:
            base_model.set_value_input_embeddings(value)
        else:
            raise NotImplementedError

    def get_value_output_embeddings(self) -> Optional[nn.Linear]:
        """
        Returns the model's output embeddings.

        Returns:
            `nn.Module`: A torch module mapping hidden states to vocabulary.
        """
        return None  # Overwrite for models with output embeddings

    def set_value_output_embeddings(self, output_embeddings: nn.Module) -> None:
        """
        Returns the model's output embeddings.

        Returns:
            `nn.Module`: A torch module mapping hidden states to vocabulary.
        """

    def set_position_embeddings(
        self, position_embeddings: Union[nn.Embedding, Tuple[nn.Embedding]]
    ) -> None:
        raise NotImplementedError(
            f"`set_position_embeddings` is not implemented for {self.__class__}`. To implement it, you should "
            f"overwrite this method in the class {self.__class__} in `modeling_{self.__class__.__module__}.py`"
        )

    def update_attn_bias(self, new_num_position_embeddings: Optional[int]) -> None:
        raise NotImplementedError(
            f"`update_attn_bias` is not implemented for {self.__class__}`. To implement it, you should "
            f"overwrite this method in the class {self.__class__} in `modeling_{self.__class__.__module__}.py`"
        )

    def resize_position_embeddings(self, new_num_position_embeddings: Optional[int]):
        if new_num_position_embeddings is not None:
            is_quantized = (
                hasattr(self, "hf_quantizer") and self.hf_quantizer is not None
            )
            wpe = self.get_position_embeddings()
            if wpe is not None:
                max_position, embed_dim = wpe.weight.shape
                if new_num_position_embeddings > max_position:
                    new_embeddings = nn.Embedding(
                        new_num_position_embeddings,
                        embed_dim,
                        device=wpe.weight.device,
                        dtype=wpe.weight.dtype,
                    )

                    # initialize all new embeddings (in particular added tokens)
                    self._init_weights(new_embeddings)
                    if is_deepspeed_zero3_enabled() and not is_quantized:
                        import deepspeed

                        params = [wpe.weight, new_embeddings.weight]
                        with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                            new_embeddings.weight.data[:max_position, :] = (
                                wpe.weight.data[:max_position, :]
                            )
                    else:
                        new_embeddings.weight.data[:max_position, :] = wpe.weight.data[
                            :max_position, :
                        ]
                    self.set_position_embeddings(new_embeddings)
                    self.config.max_position_embeddings = new_num_position_embeddings
                    self.update_attn_bias(new_num_position_embeddings)

    def prepare_attention_mask(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.FloatTensor] = None,
    ):
        batch_size = inputs.shape[0]
        # GPT2Attention mask.
        if attention_mask is not None:
            if batch_size <= 0:
                raise ValueError("batch_size has to be defined and > 0")

            if (
                self.config.causal_sfm
                and attention_mask.shape[-1] >= self.config.demographics_size
            ):
                # # Specify the indices to set to 0
                # rows = [1, 2, 2, 3, 3, 3]
                # cols = [0, 0, 1, 0, 1, 2]
                # # Set the specified indices to 0
                # attention_mask[rows, cols] = 0.0
                attention_mask = torch.concat(
                    [
                        attention_mask[..., : self.config.demographics_size],
                        attention_mask.new_ones(attention_mask.shape[:-1] + (1,)),
                        attention_mask[..., self.config.demographics_size :],
                    ],
                    dim=-1,
                )

            # The flash attention requires the original attention_mask
            if (
                not getattr(self.config, "_attn_implementation", "eager")
                == "flash_attention_2"
            ):
                attention_mask = attention_mask.view(batch_size, -1)

                # If this is sample packing, we need to great the
                if is_sample_pack(attention_mask):
                    attention_mask = create_sample_packing_attention_mask(
                        attention_mask
                    )[:, None, :, :]
                else:
                    # We create a 3D attention mask from a 2D tensor mask.
                    # Sizes are [batch_size, 1, 1, to_seq_length]
                    # So we can broadcast to [batch_size, num_heads, from_seq_length, to_seq_length]
                    # this attention mask is more simple than the triangular masking of causal attention
                    # used in OpenAI GPT, we just need to prepare the broadcast dimension here.
                    attention_mask = attention_mask[:, None, None, :]

                # Since attention_mask is 1.0 for positions we want to attend and 0.0 for
                # masked positions, this operation will create a tensor which is 0.0 for
                # positions we want to attend and the dtype's smallest value for masked positions.
                # Since we are adding it to the raw scores before the softmax, this is
                # effectively the same as removing these entirely.
                attention_mask = attention_mask.to(
                    dtype=self.dtype
                )  # fp16 compatibility
                attention_mask = (1.0 - attention_mask) * torch.finfo(self.dtype).min
        return attention_mask


class CEHRGPT2Model(CEHRGPTPreTrainedModel):

    def __init__(self, config: CEHRGPTConfig):
        super().__init__(config)

        self.include_values = config.include_values
        self.include_ttv_prediction = config.include_ttv_prediction
        self.embed_dim = config.hidden_size

        if config.use_pretrained_embeddings:
            self.initialize_pretrained_embeddings()
        else:
            self.pretrained_wte = None
        # output_embeddings() outside training, kept so that a generation builds it once
        self.register_buffer("_output_embeddings", None, persistent=False)

        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        if self.include_values:
            self.vte = nn.Embedding(config.value_vocab_size, self.embed_dim)
            self.concept_value_transformation_layer = ConceptValueTransformationLayer(
                self.embed_dim
            )

        if getattr(config, "use_time_embedding", False):
            self.time_embedding_layer = TimeEmbeddingLayer(
                embedding_size=config.n_time_embd,
                scaling_factor=config.time_embedding_scaling_factor,
            )
            self.age_embedding_layer = TimeEmbeddingLayer(
                embedding_size=config.n_time_embd,
                scaling_factor=config.age_embedding_scaling_factor,
            )
            self.time_age_proj = nn.Linear(
                self.embed_dim + 2 * config.n_time_embd, self.embed_dim
            )

        self.drop = nn.Dropout(config.embd_pdrop)
        # The decoder stack is the only backbone-specific part of this model; the
        # embedding logic above and every head/output object downstream are shared.
        backbone = getattr(config, "backbone", "gpt2")
        # Declaring `_supports_sdpa` makes transformers auto-select "sdpa" for every
        # CEHR-GPT model, but only the qwen2 block implements it - GPT2AttentionRoPE
        # always runs eager math. Normalise so the config does not claim otherwise and
        # the gpt2 backbone keeps its previous behaviour exactly.
        if (
            backbone != "qwen2"
            and getattr(config, "_attn_implementation", "eager") == "sdpa"
        ):
            config._attn_implementation = "eager"
        block_class = Qwen2Block if backbone == "qwen2" else GPT2Block
        gpt_blocks = []
        for i in range(config.num_hidden_layers):
            gpt_block = block_class(config, layer_idx=i)
            gpt_block.is_causal = True
            gpt_blocks.append(gpt_block)
        self.h = nn.ModuleList(gpt_blocks)
        self.ln_f = (
            RMSNorm(self.embed_dim, eps=getattr(config, "rms_norm_eps", 1e-6))
            if backbone == "qwen2"
            else nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        )

        if getattr(config, "use_local_attention", False):
            logger.info(
                "Local attention enabled: each token attends to the current visit "
                "and the previous %d visit(s) (vs_token_id=%s).",
                getattr(config, "local_attention_n_prev_visits", 5),
                getattr(config, "vs_token_id", None),
            )
        else:
            logger.info("Local attention disabled — using full causal attention.")

        # Model parallel
        self.model_parallel = False
        self.device_map = None

        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        # Runtime switch for differential validation, not part of the checkpoint: False keeps
        # an attention mask without padding on the flash path, as before it was dropped.
        self._drop_unpadded_flash_attention_mask = True

        self.post_init()

        # We do need to update the pre-computed attention bias matrix if sample packing requires a larger context window
        if self.config.sample_packing_max_positions > self.config.n_positions:
            logger.info(
                "Updated attn_bias to %s according to sample_packing_max_positions",
                config.sample_packing_max_positions,
            )
            self.update_attn_bias(self.config.sample_packing_max_positions)

    def initialize_pretrained_embeddings(self):
        layers = [
            nn.Embedding(self.config.vocab_size, self.config.pretrained_embedding_dim),
            nn.Linear(self.config.pretrained_embedding_dim, self.embed_dim),
            gelu_new,
        ]
        for _ in range(self.config.n_pretrained_embeddings_layers - 1):
            layers.extend(
                [
                    nn.Linear(self.embed_dim, self.embed_dim),
                    gelu_new,
                ]
            )
        self.pretrained_wte = nn.Sequential(*layers)
        # Disable the weight of the pretrained embeddings
        self.pretrained_wte[0].weight.requires_grad = False

    def parallelize(self, device_map=None):
        # Check validity of device_map
        warnings.warn(
            "`CEHRGPT2Model.parallelize` is deprecated and will be removed in v5 of Transformers, you should load your"
            " model with `device_map='balanced'` in the call to `from_pretrained`. You can also provide your own"
            " `device_map` but it needs to be a dictionary module_name to device, so for instance {'h.0': 0, 'h.1': 1,"
            " ...}",
            FutureWarning,
        )
        self.device_map = (
            get_device_map(len(self.h), range(torch.cuda.device_count()))
            if device_map is None
            else device_map
        )
        assert_device_map(self.device_map, len(self.h))
        self.model_parallel = True
        self.first_device = (
            "cpu"
            if "cpu" in self.device_map.keys()
            else "cuda:" + str(min(self.device_map.keys()))
        )
        self.last_device = "cuda:" + str(max(self.device_map.keys()))
        self.wte = self.wte.to(self.first_device)
        if self.config.use_pretrained_embeddings:
            self.pretrained_wte = self.pretrained_wte.to(self.first_device)
        if self.include_values:
            self.vte = self.vte.to(self.first_device)
            self.concept_value_transformation_layer = (
                self.concept_value_transformation_layer.to(self.first_device)
            )
        # Load onto devices
        for k, v in self.device_map.items():
            for block in v:
                cuda_device = "cuda:" + str(k)
                self.h[block] = self.h[block].to(cuda_device)
        # ln_f to last
        self.ln_f = self.ln_f.to(self.last_device)

    def deparallelize(self):
        warnings.warn(
            "Like `parallelize`, `deparallelize` is deprecated and will be removed in v5 of Transformers.",
            FutureWarning,
        )
        self.model_parallel = False
        self.device_map = None
        self.first_device = "cpu"
        self.last_device = "cpu"
        self.wte = self.wte.to("cpu")
        if self.config.use_pretrained_embeddings:
            self.pretrained_wte = self.pretrained_wte.to("cpu")
        self.vte = self.vte.to("cpu")
        self.concept_value_transformation_layer = (
            self.concept_value_transformation_layer.to("cpu")
        )
        for index in range(len(self.h)):
            self.h[index] = self.h[index].to("cpu")
        self.ln_f = self.ln_f.to("cpu")
        torch.cuda.empty_cache()

    def update_attn_bias(self, max_position_embeddings: int):
        for i in range(len(self.h)):
            self.h[i].attn.register_buffer(
                "bias",
                torch.tril(
                    torch.ones(
                        (max_position_embeddings, max_position_embeddings),
                        dtype=torch.bool,
                    )
                )
                .view(1, 1, max_position_embeddings, max_position_embeddings)
                .to(self.h[i].attn.bias.device),
                persistent=False,
            )

    def get_position_embeddings(
        self,
    ) -> Optional[Union[nn.Embedding, Tuple[nn.Embedding]]]:
        return None

    def set_position_embeddings(self, new_embeddings: nn.Embedding):
        self.wpe = new_embeddings

    def get_value_input_embeddings(self) -> nn.Module:
        return self.vte

    def set_value_input_embeddings(self, value: nn.Module):
        self.vte = value

    def concept_embeddings(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Embeddings of the concept tokens, from the pretrained embeddings where a token has one."""
        if self.config.use_pretrained_embeddings:
            pretrained_token_id_indicators = torch.isin(
                input_ids,
                torch.tensor(self.config.pretrained_token_ids).to(input_ids.device),
            )
            return torch.where(
                pretrained_token_id_indicators.unsqueeze(-1),
                self.pretrained_wte(input_ids),
                self.wte(input_ids),
            )
        return self.wte(input_ids)

    def output_embeddings(self) -> torch.Tensor:
        """The input embedding of every token: wte, with the projected pretrained embedding where a token has one."""
        if not self.training and self._output_embeddings is not None:
            return self._output_embeddings
        with torch.set_grad_enabled(self.training and torch.is_grad_enabled()):
            token_ids = torch.tensor(
                self.config.pretrained_token_ids, device=self.wte.weight.device
            )
            embeddings = self.wte.weight.clone()
            embeddings[token_ids] = self.pretrained_wte(token_ids).to(embeddings.dtype)
        if not self.training:
            self._output_embeddings = embeddings
        return embeddings

    def train(self, mode: bool = True):
        # the weights may have changed since the output embeddings were kept
        self._output_embeddings = None
        return super().train(mode)

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, new_embeddings: nn.Embedding):
        self.wte = new_embeddings

    def _prune_heads(self, heads_to_prune):
        """
        Prunes heads of the model.

        heads_to_prune: dict of {layer_num: list of heads to prune in this layer}
        """
        for layer, heads in heads_to_prune.items():
            self.h[layer].attn.prune_heads(heads)

    @reuse_unpad_data_during_forward
    def forward(
        self,
        input_ids: Optional[torch.LongTensor],
        value_indicators: Optional[torch.BoolTensor] = None,
        values: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        ages: Optional[torch.LongTensor] = None,
        epoch_times: Optional[torch.FloatTensor] = None,
        random_vectors: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CehrGptOutputWithPast]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        self.warn_if_padding_and_no_attention_mask(input_ids, attention_mask)
        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_shape[-1])

        # When causal SFM is enabled, we need to expand the context window by one to make room for the random vector
        if (
            self.config.causal_sfm
            and input_ids.shape[1] >= self.config.demographics_size
        ):
            # Convert torch.Size to a list
            shape_list = list(input_shape)
            # Increment the last dimension
            shape_list[-1] += 1
            # Convert list back to torch.Size if needed
            input_shape = torch.Size(shape_list)

        is_full_forward = past_key_values is None  # False during KV-cache generation steps
        if past_key_values is None:
            past_key_values = tuple([None] * len(self.h))
            past_length = 0
        else:
            past_length = past_key_values[0][0].size(-2)

        raw_attention_mask = attention_mask  # save before conversion for local-attention window
        attention_mask = self.prepare_attention_mask(input_ids, attention_mask)

        # The flash path un-pads the keys and values of every layer with the mask, which with a
        # KV cache copies the whole cache at every decoding step, and derives the un-pad indices
        # with several GPU-to-CPU syncs per layer (reuse_unpad_data can't share them across the
        # layers under torch.inference_mode, whose tensors have no version counter). A mask
        # without padding changes nothing, so it is dropped: one sync per forward pass instead.
        # Evaluation only, a training step would pay the sync without ever dropping its mask.
        if (
            self._drop_unpadded_flash_attention_mask
            and not self.training
            and attention_mask is not None
            and attention_mask.dim() == 2
            and getattr(self.config, "_attn_implementation", "eager")
            == "flash_attention_2"
            and not getattr(self.config, "use_local_attention", False)
            and bool(attention_mask.all())
        ):
            attention_mask = None

        # SDPA cannot take `is_causal=True` together with an explicit mask, so causality
        # has to be folded into the mask. Done once here rather than per layer: at a 16k
        # packed sequence length the combined mask is a sizeable tensor, and every layer
        # would otherwise rebuild an identical copy. The eager path does not need this -
        # it applies its own `bias` buffer inside the attention module.
        if (
            attention_mask is not None
            and getattr(self.config, "backbone", "gpt2") == "qwen2"
            and getattr(self.config, "_attn_implementation", "eager") == "sdpa"
        ):
            query_length = input_shape[-1]
            key_length = past_length + query_length
            causal_mask = self.h[0].attn.bias[
                :, :, key_length - query_length : key_length, :key_length
            ]
            attention_mask = attention_mask.masked_fill(
                ~causal_mask, torch.finfo(self.dtype).min
            )
            # Sample packing zeroes the entire row of every separator position, leaving
            # it attending to nothing. SDPA's fused kernels return NaN for such rows (the
            # math backend returns a finite average, which is why this only shows up on
            # GPU), and that NaN spreads to every position in later layers via `0 * NaN`
            # when their column is weighted. Let those positions attend to themselves so
            # no row is ever empty. Rows that already attend somewhere are unaffected,
            # because a position's own diagonal entry is unmasked whenever it is a real
            # token. The values produced at separator positions are discarded downstream:
            # their labels are -100 and their columns stay masked for every other query,
            # so nothing can leak.
            query_indices = torch.arange(query_length, device=attention_mask.device)
            attention_mask[
                ..., query_indices, query_indices + (key_length - query_length)
            ] = 0.0

        # Build visit-local attention mask when configured and fold it into attention_mask.
        # When use_local_attention is True, flash attention is never used; xformers (or
        # vanilla _attn) handles the mask instead.
        # For the flash/xformers path the local mask is a 4D additive tensor so that
        # GPT2FlashAttention can detect it (attention_mask.dim() == 4) and route to xformers.
        # - Prefill: build_local_attention_mask returns (B, 1, L, L); use as attention_mask.
        # - Decode (flash path): prepare_inputs_for_generation already zeroed out-of-window
        #   positions; convert binary raw_attention_mask to additive (B, 1, 1, KV_len).
        # - Decode/prefill (eager path): fold the local mask into the existing additive
        #   attention_mask so _attn receives a single combined bias.
        is_flash = (
            getattr(self.config, "_attn_implementation", "eager") == "flash_attention_2"
        )
        if (
            getattr(self.config, "use_local_attention", False)
            and raw_attention_mask is not None
            and getattr(self.config, "vs_token_id", None) is not None
        ):
            if is_full_forward:
                local_mask = _build_local_mask_from_config(
                    self.config, input_ids, raw_attention_mask
                )  # (B, 1, L, L) float32
            else:
                # Decode: raw_attention_mask encodes visit-window constraint already.
                local_mask = (
                    1.0 - raw_attention_mask[:, None, None, :].to(self.dtype)
                ) * torch.finfo(self.dtype).min  # (B, 1, 1, KV_len)

            if is_flash:
                # Replace binary attention_mask with the 4D additive local mask.
                # GPT2FlashAttention detects dim==4 and routes to xformers/vanilla.
                # When xformers is available and this is a full forward pass (not
                # single-step decode), pre-expand to (B, H, L, L) with alignment
                # padding once so all layers share a single allocation rather than
                # each allocating their own (B, H, L, L) buffer.
                if HAS_XFORMERS and is_full_forward:
                    # Pre-expand to (B, H, L, L) once; all layers share this allocation.
                    attention_mask = _expand_local_mask_for_xformers(
                        local_mask, self.config.n_head, _effective_compute_dtype(self.dtype)
                    )
                else:
                    # Decode path (B, 1, 1, KV_len) or no xformers: keep as-is;
                    # GPT2FlashAttention will expand per-layer or route to SDPA.
                    attention_mask = local_mask.to(self.dtype)
            else:
                # Eager: add local mask into the existing additive attention_mask.
                attention_mask = attention_mask + local_mask.to(attention_mask.dtype)
        # Prepare head mask if needed
        # 1.0 in head_mask indicate we keep the head
        # attention_probs has shape bsz x n_heads x N x N
        # head_mask has shape n_layer x batch x n_heads x N x N
        head_mask = self.get_head_mask(head_mask, self.config.n_layer)

        input_embeddings = self.concept_embeddings(input_ids)

        if self.config.causal_sfm and input_shape[1] >= self.config.demographics_size:
            demographic_embeddings = input_embeddings[
                :, : self.config.demographics_size
            ]
            medical_event_embeddings = input_embeddings[
                :, self.config.demographics_size :
            ]
            if random_vectors is None:
                random_vectors = torch.rand_like(input_embeddings[:, :1])

            input_embeddings = torch.concat(
                [demographic_embeddings, random_vectors, medical_event_embeddings],
                dim=1,
            )
            if position_ids is not None:
                position_ids = torch.concat(
                    [
                        position_ids[:, : self.config.demographics_size],
                        position_ids[:, :1],
                        position_ids[:, self.config.demographics_size :],
                    ],
                    dim=1,
                )

        if self.include_values:
            if (
                self.config.causal_sfm
                and input_shape[1] >= self.config.demographics_size
            ):
                values = torch.concat(
                    [torch.zeros_like(values[:, :1], dtype=torch.int32), values],
                    dim=1,
                )
                value_indicators = torch.concat(
                    [
                        torch.zeros_like(value_indicators[:, :1]).to(torch.bool),
                        value_indicators,
                    ],
                    dim=1,
                )
            value_embeddings = self.vte(values)
            # Combine the value and concept embeddings together
            input_embeddings = self.concept_value_transformation_layer(
                concept_embeddings=input_embeddings,
                value_indicators=value_indicators,
                value_embeddings=value_embeddings,
            )

        if (
            getattr(self.config, "use_time_embedding", False)
            and ages is not None
            and epoch_times is not None
        ):
            age_embeddings = self.age_embedding_layer(ages.to(torch.float))
            time_embeddings = self.time_embedding_layer(epoch_times)
            input_embeddings = gelu_new(
                self.time_age_proj(
                    torch.cat([input_embeddings, age_embeddings, time_embeddings], dim=-1)
                )
            )

        hidden_states = self.drop(input_embeddings)

        if getattr(self.config, "backbone", "gpt2") == "qwen2":
            # The Qwen2 backbone uses standard sequential positions for its rotary
            # embeddings. `position_ids` arrives here holding patient ages (that is what
            # the GPT-2 backbone's age-based rotary consumes), so it is deliberately
            # replaced rather than reused. Built after the causal-SFM expansion above so
            # the length always matches `hidden_states`.
            # Under sample packing the positions run continuously across packed segments;
            # that is harmless because rotary embeddings are relative and the
            # block-diagonal attention mask already prevents cross-segment attention.
            position_ids = (
                torch.arange(
                    past_length,
                    past_length + hidden_states.shape[1],
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                .unsqueeze(0)
                .expand(hidden_states.shape[0], -1)
            )

        output_shape = (-1,) + input_shape[1:] + (hidden_states.size(-1),)

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        presents = () if use_cache else None
        all_self_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        for i, (block, layer_past) in enumerate(zip(self.h, past_key_values)):
            # Model parallel
            if self.model_parallel:
                torch.cuda.set_device(hidden_states.device)
                # Ensure layer_past is on same device as hidden_states (might not be correct)
                if layer_past is not None:
                    layer_past = tuple(
                        past_state.to(hidden_states.device) for past_state in layer_past
                    )
                # Ensure that attention_mask is always on the same device as hidden_states
                if attention_mask is not None:
                    attention_mask = attention_mask.to(hidden_states.device)
                if isinstance(head_mask, torch.Tensor):
                    head_mask = head_mask.to(hidden_states.device)

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            if self.gradient_checkpointing and self.training:
                outputs = self._gradient_checkpointing_func(
                    block.__call__,
                    hidden_states,
                    position_ids,
                    None,
                    attention_mask,
                    head_mask[i],
                    None,
                    None,
                    use_cache,
                    output_attentions,
                )
            else:
                outputs = block(
                    hidden_states,
                    position_ids=position_ids,
                    layer_past=layer_past,
                    attention_mask=attention_mask,
                    head_mask=head_mask[i],
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                )

            hidden_states = outputs[0]
            if use_cache is True:
                presents = presents + (outputs[1],)

            if output_attentions:
                all_self_attentions = all_self_attentions + (
                    outputs[2 if use_cache else 1],
                )

            # Model Parallel: If it's the last layer for that device, put things on the next device
            if self.model_parallel:
                for k, v in self.device_map.items():
                    if i == v[-1] and "cuda:" + str(k) != self.last_device:
                        hidden_states = hidden_states.to("cuda:" + str(k + 1))

        hidden_states = self.ln_f(hidden_states)

        hidden_states = hidden_states.view(output_shape)
        # Add last hidden state
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v
                for v in [
                    hidden_states,
                    presents,
                    all_hidden_states,
                    all_self_attentions,
                ]
                if v is not None
            )

        return CehrGptOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=presents,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )


class LinearProbModule(CEHRGPTPreTrainedModel):

    def __init__(self, config: Union[CEHRGPTConfig, PretrainedConfig]):
        super().__init__(config)
        self.embed_dim = config.hidden_size
        if config.linear_prob_n_layer:
            self.linear_prob_n_layer = max(
                min(config.num_hidden_layers, config.linear_prob_n_layer), 1
            )
        else:
            self.linear_prob_n_layer = config.num_hidden_layers
        logger.info("linear_prob_n_layer is set to %s", self.linear_prob_n_layer)
        linear_prob_blocks = []
        for i in range(self.linear_prob_n_layer):
            linear_prob_block = LinearProbBlock(config, layer_idx=i)
            linear_prob_block.is_causal = True
            linear_prob_blocks.append(linear_prob_block)
        self.linear_prob = nn.ModuleList(linear_prob_blocks)

        # Model parallel
        self.model_parallel = False
        self.device_map = None
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

        # We do need to update the pre-computed attention bias matrix if sample packing requires a larger context window
        if self.config.sample_packing_max_positions > self.config.n_positions:
            logger.info(
                "Updated attn_bias to %s according to sample_packing_max_positions",
                config.sample_packing_max_positions,
            )
            self.update_attn_bias(self.config.sample_packing_max_positions)

    def parallelize(self, device_map=None):
        # Check validity of device_map
        warnings.warn(
            "`CEHRGPT2Model.parallelize` is deprecated and will be removed in v5 of Transformers, you should load your"
            " model with `device_map='balanced'` in the call to `from_pretrained`. You can also provide your own"
            " `device_map` but it needs to be a dictionary module_name to device, so for instance {'h.0': 0, 'h.1': 1,"
            " ...}",
            FutureWarning,
        )
        self.device_map = (
            get_device_map(len(self.linear_prob), range(torch.cuda.device_count()))
            if device_map is None
            else device_map
        )
        assert_device_map(self.device_map, len(self.h))
        self.model_parallel = True
        # Load onto devices
        for k, v in self.device_map.items():
            for block in v:
                cuda_device = "cuda:" + str(k)
                self.linear_prob[block] = self.linear_prob[block].to(cuda_device)

    def deparallelize(self):
        warnings.warn(
            "Like `parallelize`, `deparallelize` is deprecated and will be removed in v5 of Transformers.",
            FutureWarning,
        )
        self.model_parallel = False
        self.device_map = None
        for index in range(len(self.linear_prob)):
            self.linear_prob[index] = self.linear_prob[index].to("cpu")
        torch.cuda.empty_cache()

    def update_attn_bias(self, max_position_embeddings: int):
        for i in range(len(self.linear_prob)):
            self.linear_prob[i].crossattention.register_buffer(
                "bias",
                torch.tril(
                    torch.ones(
                        (max_position_embeddings, max_position_embeddings),
                        dtype=torch.bool,
                    )
                )
                .view(1, 1, max_position_embeddings, max_position_embeddings)
                .to(self.linear_prob[i].crossattention.bias.device),
                persistent=False,
            )

    @reuse_unpad_data_during_forward
    def forward(
        self,
        linear_prob_hidden_state: Optional[torch.LongTensor],
        all_encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
    ) -> Union[Tuple, CehrGptOutputWithPast]:

        encoder_attention_mask = self.prepare_attention_mask(
            linear_prob_hidden_state, encoder_attention_mask
        )
        for i, encoder_hidden_states in enumerate(
            all_encoder_hidden_states[-self.linear_prob_n_layer :]
        ):
            # Model parallel
            if self.model_parallel:
                torch.cuda.set_device(linear_prob_hidden_state.device)
                # Ensure that attention_mask is always on the same device as hidden_states
                if encoder_hidden_states is not None:
                    encoder_hidden_states = encoder_hidden_states.to(
                        linear_prob_hidden_state.device
                    )
                if encoder_attention_mask is not None:
                    encoder_attention_mask = encoder_attention_mask.to(
                        linear_prob_hidden_state.device
                    )

            linear_prob_layer = self.linear_prob[i]
            if self.gradient_checkpointing and self.training:
                linear_prob_hidden_state = self._gradient_checkpointing_func(
                    linear_prob_layer.__call__,
                    linear_prob_hidden_state,
                    encoder_hidden_states,
                    encoder_attention_mask,
                )
            else:
                linear_prob_hidden_state = linear_prob_layer(
                    hidden_states=linear_prob_hidden_state,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                )

            # Model Parallel: If it's the last layer for that device, put things on the next device
            if self.model_parallel:
                for k, v in self.device_map.items():
                    if i == v[-1] and "cuda:" + str(k) != self.last_device:
                        linear_prob_hidden_state = linear_prob_hidden_state.to(
                            "cuda:" + str(k + 1)
                        )

        return linear_prob_hidden_state


class CEHRGPT2LMHeadModel(CEHRGPTPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight", "value_head.weight"]

    def __init__(self, config: CEHRGPTConfig):
        super().__init__(config)
        self.cehrgpt = CEHRGPT2Model(config)
        if self.config.include_ttv_prediction:
            self.tte_head = VisitTimeToEventHead(config.n_embd)

        if self.config.use_sub_time_tokenization:
            self.time_token_lm_head = nn.Linear(
                config.n_embd // 3, config.time_token_vocab_size, bias=False
            )

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if self.config.include_values:
            self.value_head = nn.Linear(
                config.n_embd, config.value_vocab_size, bias=False
            )
            # Combines h_t with the embedding of token t+1, so the value bin is predicted
            # for a known lab instead of averaged over every token that could come next
            self.value_condition_layer = nn.Sequential(
                nn.Linear(2 * config.n_embd, config.n_embd),
                nn.GELU(approximate="tanh"),
                nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon),
            )
        if self.config.include_age_at_vs_prediction:
            self.age_at_vs_head = nn.Linear(
                config.n_embd, config.age_at_vs_vocab_size, bias=False
            )
        if self.config.include_year_at_vs_prediction:
            self.year_at_vs_head = nn.Linear(
                config.n_embd, config.year_at_vs_vocab_size, bias=False
            )

        self.motor_time_bins = None
        self._motor_time_bins_on_device = None
        self.linear_prob = None
        self.motor_tte = None

        if self.config.include_motor_time_to_event:
            self.enable_motor_tte()

        # The patient timeline QA head. It is switched on and off by the trainer (open_vocab_start_step):
        # until then the forward pass skips it
        self.open_vocab_head = None
        self.open_vocab_active = True

        # Model parallel
        self.model_parallel = False
        self.device_map = None

        # Initialize weights and apply final processing
        self.post_init()

        if self.config.include_open_vocab:
            self.enable_open_vocab()
        # Private validation switches used by the differential equivalence tests.
        # Production behavior keeps both at their optimized defaults.  Keeping the
        # switches off the serialized config avoids changing checkpoint semantics.
        self._generation_share_prompt_prefill = True
        self._generation_track_ages_override = None
        self._generation_last_token_logits_only = True
        # (tokenizer, lookup) of _get_generation_time_delta_lookup
        self._generation_time_delta_lookup = None

    def _get_generation_time_delta_lookup(
        self, cehrgpt_tokenizer, device: torch.device
    ) -> torch.Tensor:
        """
        The days every token moves time forward by, indexed by token id.

        Built with a pass over the whole vocabulary, so it is kept for the next generations with
        the same tokenizer rather than rebuilt for every call of generate.
        """
        cached = self._generation_time_delta_lookup
        if (
            cached is not None
            and cached[0] is cehrgpt_tokenizer
            and cached[1].device == device
            and cached[1].shape[0] == self.config.vocab_size
        ):
            return cached[1]
        time_delta_lookup = torch.zeros(
            self.config.vocab_size, dtype=torch.float32, device=device
        )
        time_token_ids = []
        time_token_days = []
        for token, token_id in cehrgpt_tokenizer.get_vocab().items():
            if token_id < self.config.vocab_size and is_att_token(token):
                time_token_ids.append(token_id)
                time_token_days.append(extract_time_interval_in_days(token))
        if time_token_ids:
            time_delta_lookup[torch.tensor(time_token_ids, device=device)] = (
                torch.tensor(time_token_days, dtype=torch.float32, device=device)
            )
        self._generation_time_delta_lookup = (cehrgpt_tokenizer, time_delta_lookup)
        return time_delta_lookup

    def _can_use_static_kv_cache(self, model_kwargs, outputs_layer_states: bool) -> bool:
        """
        Whether generation can keep its KV cache in a StaticKeyValueCache.

        The attention that appends to it in place is the flash attention of the gpt2 backbone
        without an attention mask, so the prompts must have no padding (their mask is then
        dropped in evaluation) and nothing else can be in the way of that call.
        """
        config = self.cehrgpt.config
        attention_mask = model_kwargs.get("attention_mask")
        return (
            not self.training
            and not outputs_layer_states
            and bool(model_kwargs.get("use_cache", False))
            and getattr(config, "backbone", "gpt2") == "gpt2"
            and getattr(config, "_attn_implementation", "eager") == "flash_attention_2"
            and not getattr(config, "use_local_attention", False)
            and not config.causal_sfm
            and not self.cehrgpt.model_parallel
            and self.cehrgpt._drop_unpadded_flash_attention_mask
            and attention_mask is not None
            and bool(attention_mask.all())
        )

    @staticmethod
    def _scatter_active_rows(
        probabilities: torch.Tensor,
        active_rows: Optional[torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        """
        The probabilities of the active rows of a batch, as the probabilities of the batch.

        The rows that are not active get all their probability on the first token.
        """
        if active_rows is None:
            return probabilities
        batch_probabilities = probabilities.new_zeros(
            (batch_size, probabilities.shape[-1])
        )
        batch_probabilities[:, 0] = 1.0
        return batch_probabilities.index_copy_(0, active_rows, probabilities)

    def _can_share_generation_prompt_prefill(self) -> bool:
        return (
            self._generation_share_prompt_prefill
            and getattr(self.config, "_attn_implementation", "eager")
            != "flash_attention_2"
        )

    def parallelize(self, device_map=None):
        warnings.warn(
            "`GPT2LMHeadModel.parallelize` is deprecated and will be removed in v5 of Transformers, you should load"
            " your model with `device_map='balanced'` in the call to `from_pretrained`. You can also provide your own"
            " `device_map` but it needs to be a dictionary module_name to device, so for instance {'transformer.h.0':"
            " 0, 'transformer.h.1': 1, ...}",
            FutureWarning,
        )
        self.device_map = (
            get_device_map(len(self.cehrgpt.h), range(torch.cuda.device_count()))
            if device_map is None
            else device_map
        )
        assert_device_map(self.device_map, len(self.cehrgpt.h))
        self.cehrgpt.parallelize(self.device_map)
        self.lm_head = self.lm_head.to(self.cehrgpt.first_device)
        if self.config.include_values:
            self.value_head = self.value_head.to(self.cehrgpt.first_device)
        if self.config.include_ttv_prediction:
            self.tte_head = self.tte_head.to(self.cehrgpt.first_device)
        if self.config.include_motor_time_to_event:
            if self.linear_prob is not None:
                self.linear_prob.parallelize(self.device_map)
            self.motor_tte = self.motor_tte.to(self.cehrgpt.first_device)
        self.model_parallel = True

    def deparallelize(self):
        warnings.warn(
            "Like `parallelize`, `deparallelize` is deprecated and will be removed in v5 of Transformers.",
            FutureWarning,
        )
        self.cehrgpt.deparallelize()
        self.cehrgpt = self.cehrgpt.to("cpu")
        self.lm_head = self.lm_head.to("cpu")
        if self.config.include_values:
            self.value_head = self.value_head.to("cpu")
        if self.config.include_ttv_prediction:
            self.tte_head = self.tte_head.to("cpu")
        if self.config.include_motor_time_to_event:
            if self.linear_prob is not None:
                self.linear_prob.deparallelize()
                self.linear_prob = self.linear_prob.to("cpu")
            self.motor_tte = self.motor_tte.to("cpu")
        self.model_parallel = False
        torch.cuda.empty_cache()

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def compute_next_value_logits(
        self, hidden_states: torch.Tensor, next_token_ids: torch.LongTensor
    ) -> torch.Tensor:
        """
        Value logits of the tokens in `next_token_ids`, predicted from the hidden states one step earlier.

        hidden_states is (..., n_embd) and next_token_ids has the same leading shape; position i of
        hidden_states is the state just before next_token_ids[i] is consumed.
        """
        # The same concept embeddings the model reads as input, so a token with a pretrained
        # embedding is described to the value head the same way
        next_token_embeddings = self.cehrgpt.concept_embeddings(
            next_token_ids.to(self.cehrgpt.wte.weight.device)
        ).to(device=hidden_states.device, dtype=hidden_states.dtype)
        value_hidden_states = self.value_condition_layer(
            torch.cat([hidden_states, next_token_embeddings], dim=-1)
        )
        return self.value_head(value_hidden_states)

    def get_value_output_embeddings(self):
        if self.config.include_values:
            return self.value_head
        return None

    def set_value_output_embeddings(self, new_embeddings):
        if self.config.include_values:
            self.value_head = new_embeddings

    def get_position_embeddings(self) -> Union[nn.Embedding, Tuple[nn.Embedding]]:
        return self.cehrgpt.get_position_embeddings()

    def set_position_embeddings(self, new_embeddings: nn.Embedding):
        self.cehrgpt.set_position_embeddings(new_embeddings)

    def update_attn_bias(self, max_position_embeddings: int):
        self.cehrgpt.update_attn_bias(max_position_embeddings)
        if self.linear_prob is not None:
            self.linear_prob.update_attn_bias(max_position_embeddings)

    def update_motor_tte_vocab_size(
        self, motor_tte_vocab_size: Optional[int] = None
    ) -> None:
        update_motor_tte_layer = False
        if motor_tte_vocab_size and motor_tte_vocab_size > 0:
            if self.config.include_motor_time_to_event:
                if self.config.motor_tte_vocab_size != motor_tte_vocab_size:
                    self.config.include_motor_time_to_event = True
                    self.config.motor_tte_vocab_size = motor_tte_vocab_size
                    update_motor_tte_layer = True
            else:
                self.config.include_motor_time_to_event = True
                self.config.motor_tte_vocab_size = motor_tte_vocab_size
                update_motor_tte_layer = True

        if update_motor_tte_layer:
            self.enable_motor_tte()

    def enable_motor_tte(self):
        if str(self.config.motor_time_bins[-1]).lower().startswith("inf"):
            self.config.motor_time_bins[-1] = float("inf")
        self.motor_time_bins = torch.tensor(
            self.config.motor_time_bins, dtype=torch.float32
        )
        self._motor_time_bins_on_device = None
        self.linear_prob = (
            None if self.config.motor_head_on_decoder else LinearProbModule(self.config)
        )
        self.motor_tte = MotorTaskHead(
            input_dim=self.config.n_embd,
            motor_tte_vocab_size=self.config.motor_tte_vocab_size,
            motor_num_time_pieces=self.config.motor_num_time_pieces,
            task_prevalence_rates=getattr(self.config, "motor_task_prevalence_rates", None),
            pretrained_task_dim=(
                self.config.pretrained_embedding_dim
                if self.config.tie_motor_task_embeddings
                else None
            ),
        )

    def enable_open_vocab(self, question_embeddings: Optional[torch.Tensor] = None):
        """
        Add the patient timeline QA head: it reads the global (linear probing) and the local (last
        transformer layer) state at the prediction points of the MOTOR head and answers any question
        given by the embedding of its name. The embeddings of all the questions are a frozen buffer of
        the model, so a checkpoint is self-contained.
        """
        config = self.config
        self.open_vocab_head = OpenVocabularyHead(
            feature_dim=2 * config.n_embd,
            question_dim=config.open_vocab_question_dim,
            hidden_dim=config.n_embd,
            num_time_pieces=config.motor_num_time_pieces,
            residual_dim=config.open_vocab_residual_dim,
        )
        # post_init has run, so the head keeps its own initialisation; mark it for later loads too
        for module in self.open_vocab_head.modules():
            module.keep_initialization = True
        if self.motor_tte is not None:
            # a head added to a model that was loaded on a device, or in a lower precision
            reference = self.motor_tte.final_layer.weight
            self.open_vocab_head.to(device=reference.device, dtype=reference.dtype)
        shape = (config.open_vocab_num_question_rows, config.open_vocab_question_dim)
        if question_embeddings is None:
            question_embeddings = torch.zeros(shape, dtype=torch.float32)
        device = self.open_vocab_head.final_layer.weight.device
        self.register_buffer("question_embeddings", torch.zeros(shape, dtype=torch.float32, device=device), persistent=True)
        self.set_question_embeddings(question_embeddings)

    def set_question_embeddings(self, question_embeddings: torch.Tensor):
        shape = (self.config.open_vocab_num_question_rows, self.config.open_vocab_question_dim)
        question_embeddings = torch.as_tensor(question_embeddings, dtype=torch.float32)
        if tuple(question_embeddings.shape) != shape:
            raise ValueError(f"question embeddings of shape {tuple(question_embeddings.shape)}, expected {shape}")
        self.question_embeddings.data.copy_(question_embeddings)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        cehrgpt_tokenizer,
        past_key_values=None,
        inputs_embeds=None,
        prompt_prefill=None,
        return_prompt_prefill=False,
        static_kv_cache=False,
        drop_finished_sequences=False,
        **kwargs,
    ):
        # prompt_prefill, return_prompt_prefill, static_kv_cache and drop_finished_sequences
        # are arguments of generate consumed by _sample. They are named here because generate
        # only accepts the arguments of this method and of forward.
        ages = kwargs.get("ages")
        # Omit tokens covered by past_key_values
        if past_key_values:
            past_length = past_key_values[0][0].shape[2]
            # Subtract the past_length by 1 due to the random vector
            if self.cehrgpt.config.causal_sfm:
                past_length -= 1
            # Some generation methods already pass only the last input ID
            if input_ids.shape[1] > past_length:
                remove_prefix_length = past_length
            else:
                # Default to old behavior: keep only final ID
                remove_prefix_length = input_ids.shape[1] - 1

            input_ids = input_ids[:, remove_prefix_length:]
            # Generation callers may keep only the age of the newest token once
            # the prefix is represented by the KV cache.  Otherwise trim the
            # full age history in lockstep with input_ids.
            if ages is not None and ages.shape[1] > 1:
                ages = ages[:, remove_prefix_length:]

        attention_mask = kwargs.get("attention_mask", None)
        random_vectors = kwargs.get("random_vectors", None)

        # During KV-cache generation steps, enforce visit-local attention by
        # zeroing out positions outside the window in the attention_mask.
        # full_input_ids is the complete sequence (prompt + all generated tokens);
        # we use it before input_ids is truncated below.
        if (
            past_key_values
            and attention_mask is not None
            and getattr(self.config, "use_local_attention", False)
            and getattr(self.config, "vs_token_id", None) is not None
        ):
            full_input_ids = input_ids  # (B, full_L) — before KV-cache truncation
            # build_local_attention_mask returns (B, 1, full_L, full_L); the last
            # row [-1] is the window for the new query token (0.0 = allowed, NEG_INF = blocked).
            local_mask = _build_local_mask_from_config(
                self.config, full_input_ids
            )  # (B, 1, full_L, full_L)
            local_window = (local_mask[:, 0, -1, :] == 0).long()  # (B, full_L)
            # attention_mask may be shorter than full_input_ids if causal_sfm
            # inserted a random-vector slot; align by taking the last L positions.
            L = attention_mask.shape[1]
            attention_mask = attention_mask & local_window[:, -L:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        if self.cehrgpt.include_values:
            value_indicators = kwargs.get(
                "value_indicators", torch.zeros_like(input_ids).to(torch.bool)
            )
            values = kwargs.get(
                "values",
                torch.zeros_like(
                    input_ids,
                    dtype=torch.int32,
                ),
            )
            # Omit tokens covered by past_key_values
            if past_key_values:
                past_length = past_key_values[0][0].shape[2]
                # Some generation methods already pass only the last input ID
                if value_indicators.shape[1] > past_length:
                    remove_prefix_length = past_length
                else:
                    # Default to old behavior: keep only final ID
                    remove_prefix_length = value_indicators.shape[1] - 1
                value_indicators = value_indicators[:, remove_prefix_length:]
                values = values[:, remove_prefix_length:]

            model_inputs.update(
                {"value_indicators": value_indicators, "values": values}
            )

        model_inputs.update(
            {
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "ages": ages,
                "attention_mask": attention_mask,
                "random_vectors": random_vectors,
                # Autoregressive generation only consumes language-model logits.
                # A MOTOR checkpoint must not run its linear-probe stack during
                # prompt prefill or retain every layer's hidden states.
                "output_motor_features": False,
                # Generation consumes only outputs.logits[:, -1, :].  Projecting
                # every prompt hidden state through the vocabulary head wastes a
                # large matrix multiplication during prefill.
                "logits_to_keep": (
                    1 if self._generation_last_token_logits_only else None
                ),
            }
        )

        return model_inputs

    def _get_motor_time_bins(self, device: torch.device) -> torch.Tensor:
        """
        The MOTOR time bins on `device`, copied once.

        They live on the CPU, and copying them in every loss call is a blocking host-to-device
        transfer that makes the CPU wait for the GPU each step. A plain attribute, not a buffer,
        so that model.to(dtype) cannot round the bin edges (bfloat16 cannot hold 365 exactly).
        """
        cached = self._motor_time_bins_on_device
        if cached is None or cached.device != device:
            cached = self.motor_time_bins.to(device)
            self._motor_time_bins_on_device = cached
        return cached

    def open_vocab_nll_loss(
        self,
        global_hidden_states,
        local_hidden_states,
        motor_tte_task_indicators,
        motor_censor_times,
        question_rows,
        event_rows,
        event_questions,
        event_times,
    ):
        """
        The loss of the patient timeline QA head at the prediction points of the MOTOR head, for the
        questions given by question_rows (rows of the question embedding buffer).
        """
        with torch.profiler.record_function("open_vocab_loss"):
            n_embd = self.config.n_embd
            mask = motor_tte_task_indicators.to(torch.bool)
            features = torch.cat(
                [
                    global_hidden_states[mask].view(-1, n_embd),
                    local_hidden_states[mask].view(-1, n_embd),
                ],
                dim=-1,
            )
            censor_times = motor_censor_times[mask].view(-1)
            embeddings = self.question_embeddings[question_rows].to(features.dtype)
            hazards = self.open_vocab_head(features, embeddings).float()
            return open_vocab_nll_loss(
                hazards,
                event_rows,
                event_questions,
                event_times,
                censor_times,
                self._get_motor_time_bins(hazards.device),
            )

    def motor_nll_loss(self, *args, **kwargs):
        # A named range, so a GPU profile shows how much of a step the MOTOR loss takes
        with torch.profiler.record_function("motor_loss"):
            return self._motor_nll_loss(*args, **kwargs)

    def _motor_nll_loss(
        self,
        hidden_states,
        motor_row_indices,
        motor_col_indices,
        motor_values,
        motor_censor_times,
        motor_tte_task_indicators,
        motor_end_index,
    ):
        """
        Computes the negative log-likelihood (NLL) loss using the LogNormal distribution.

        for modeling time-to-event data at each visit.
        """
        motor_end_index = motor_end_index.sum().item()

        motor_row_indices = motor_row_indices.view((-1, 1))[:motor_end_index]
        motor_col_indices = motor_col_indices.view((-1, 1))[:motor_end_index]
        motor_values = motor_values.view((-1, 1))[:motor_end_index]

        motor_censor_times = motor_censor_times[motor_tte_task_indicators].view(-1, 1)
        time_vectors = torch.tile(
            motor_censor_times, (1, self.config.motor_tte_vocab_size)
        )
        time_vectors[motor_row_indices, motor_col_indices] = motor_values

        event_indicators = torch.zeros(
            (motor_censor_times.shape[0], self.config.motor_tte_vocab_size),
            dtype=torch.bool,
            device=hidden_states.device,
        )
        event_indicators[motor_row_indices, motor_col_indices] = True

        event_indicators_3d = event_indicators[:, None, :]

        motor_time_bins = self._get_motor_time_bins(hidden_states.device)
        start_times = motor_time_bins[:-1]
        end_times = motor_time_bins[1:]
        bin_widths = end_times - start_times
        bin_widths_broadcast = bin_widths[None, :, None]  # (1, n_bins, 1)
        start_times_broadcast = start_times[None, :, None]  # (1, n_bins, 1)
        end_times_broadcast = end_times[None, :, None]
        time_vectors_3d = time_vectors[:, None, :]

        time_diff = time_vectors_3d - start_times_broadcast
        time_in_bin = torch.clamp(time_diff, min=0)  # First clamp to 0
        time_in_bin = torch.minimum(
            time_in_bin, bin_widths_broadcast
        )  # Then apply upper bound
        # Optimized mask computation
        mask = time_in_bin > 0

        # More efficient log computation with better constant
        log_constant = 1e-8  # Better numerical stability than 1e-10
        time_in_bin_log = torch.where(
            mask, torch.log2(torch.clamp(time_in_bin, min=log_constant)), -torch.inf
        )

        # Event indicator computation in target shape
        time_in_range = (time_vectors_3d >= start_times_broadcast) & (
            time_vectors_3d < end_times_broadcast
        )
        event_in_bin = event_indicators_3d & time_in_range

        tte_features = hidden_states[motor_tte_task_indicators].view(
            (-1, self.config.n_embd)
        )
        # Get Exponential parameters from model
        time_dependent_logits = self.motor_tte(tte_features)

        # Compute event loss
        # Calculate the accumulative hazard
        # exp(-sum_{j} lambda_j)
        num_predictions = motor_censor_times.shape[0]
        normalizer = num_predictions * self.config.motor_tte_vocab_size
        survival_loss = (
            bounded_exp2(
                time_dependent_logits + time_in_bin_log,
                self.config.motor_max_log2_cumulative_hazard,
            ).sum()
            / normalizer
        )
        event_loss = (
            -math.log(2) * torch.where(event_in_bin, time_dependent_logits, 0).sum() / normalizer
        )
        return survival_loss + event_loss

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        value_indicators: Optional[torch.BoolTensor] = None,
        values: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        random_vectors: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        true_value_indicators: Optional[torch.BoolTensor] = None,
        true_values: Optional[torch.LongTensor] = None,
        time_to_visits: Optional[torch.FloatTensor] = None,
        time_token_indicators: Optional[torch.BoolTensor] = None,
        sub_time_tokens: Optional[torch.LongTensor] = None,
        motor_row_indices: Optional[torch.LongTensor] = None,
        motor_col_indices: Optional[torch.LongTensor] = None,
        motor_values: Optional[torch.FloatTensor] = None,
        motor_censor_times: Optional[torch.FloatTensor] = None,
        motor_tte_task_indicators: Optional[torch.BoolTensor] = None,
        motor_end_index: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_motor_features: Optional[bool] = None,
        logits_to_keep: Optional[int] = None,
        return_dict: Optional[bool] = None,
        ages: Optional[torch.FloatTensor] = None,
        epoch_times: Optional[torch.FloatTensor] = None,
        age_reconstruction: Optional[torch.LongTensor] = None,
        year_reconstruction: Optional[torch.LongTensor] = None,
        open_vocab_question_rows: Optional[torch.LongTensor] = None,
        open_vocab_event_rows: Optional[torch.LongTensor] = None,
        open_vocab_event_questions: Optional[torch.LongTensor] = None,
        open_vocab_event_times: Optional[torch.FloatTensor] = None,
    ) -> Union[Tuple, CehrGptCausalLMOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
        Labels for language modeling. Note that the labels **are shifted** inside the model, i.e. you can set
        `labels = input_ids` Indices are selected in `[-100, 0, ..., config.vocab_size]` All labels set to `-100`
        are ignored (masked), the loss is only computed for labels in `[0, ..., config.vocab_size]`
        """
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        motor_head_on_decoder = self.config.motor_head_on_decoder
        # The cross-attention stack needs every layer's hidden states; the decoder-head
        # ablation needs nothing beyond the final hidden state
        compute_motor_features = (
            self.config.include_motor_time_to_event
            and output_motor_features is not False
            and not motor_head_on_decoder
        )

        transformer_outputs = self.cehrgpt(
            input_ids,
            value_indicators=value_indicators,
            values=values,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=ages,
            ages=ages,
            epoch_times=epoch_times,
            random_vectors=random_vectors,
            head_mask=head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states
            or compute_motor_features,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]
        # get rid of the random vector:
        if (
            self.config.causal_sfm
            and hidden_states.shape[1] > self.config.demographics_size + 1
        ):
            hidden_states = torch.concat(
                [
                    hidden_states[:, : self.config.demographics_size],
                    hidden_states[:, self.config.demographics_size + 1 :],
                ],
                dim=1,
            )

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.cehrgpt.first_device)
            hidden_states = hidden_states.to(self.lm_head.weight.device)

        if logits_to_keep is not None:
            if labels is not None:
                raise ValueError(
                    "logits_to_keep cannot be used when labels are provided"
                )
            if logits_to_keep <= 0:
                raise ValueError("logits_to_keep must be a positive integer")
            logits_hidden_states = hidden_states[:, -logits_to_keep:, :]
        else:
            logits_hidden_states = hidden_states

        if self.config.tie_pretrained_embeddings:
            # lm_head is tied to wte, which lacks the pretrained embeddings
            lm_logits = f.linear(logits_hidden_states, self.cehrgpt.output_embeddings())
        else:
            lm_logits = self.lm_head(logits_hidden_states)

        linear_prob_hidden_states = None
        # We don't process this during the generation phase, indicated by
        # attention_mask.shape[1] != hidden_states.shape[1].  When attention_mask
        # is None (e.g. called from RL PG/KL forward pass without a mask) we treat
        # the full sequence as non-generation context.
        if (
            compute_motor_features
            and attention_mask is not None
            and attention_mask.shape[1] == input_ids.shape[1]
        ):
            # all hidden states also contains the first embedding layer outputs so we remove the first layer
            all_hidden_states = transformer_outputs[2][1:]
            assert self.config.num_hidden_layers == len(all_hidden_states), (
                "self.config.num_hidden_layers == len(all_hidden_states) must be true, "
                f"but received {self.config.num_hidden_layers} and {len(all_hidden_states)}"
            )
            linear_prob_input_ids = torch.full_like(
                input_ids,
                self.config.linear_prob_token_id,
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
            linear_prob_hidden_states = self.cehrgpt.wte(linear_prob_input_ids)
            # Build the visit-local encoder_attention_mask for the linear probe.
            # When xformers is available, pre-expand to (B, H, L, L) once so all
            # linear_prob layers share one allocation instead of each allocating
            # their own (B, H, L, L) buffer.
            linear_prob_encoder_mask = attention_mask
            if (
                getattr(self.config, "use_local_attention", False)
                and getattr(self.config, "vs_token_id", None) is not None
            ):
                local_mask = _build_local_mask_from_config(
                    self.config, input_ids, attention_mask
                )  # (B, 1, L, L)
                linear_prob_encoder_mask = (
                    _expand_local_mask_for_xformers(
                        local_mask,
                        self.config.n_head,
                        _effective_compute_dtype(hidden_states.dtype),
                    )
                    if HAS_XFORMERS
                    else local_mask.to(_effective_compute_dtype(hidden_states.dtype))
                )
            linear_prob_hidden_states = self.linear_prob(
                linear_prob_hidden_states,
                all_hidden_states,
                linear_prob_encoder_mask,
            )

        motor_hidden_states = (
            hidden_states if motor_head_on_decoder else linear_prob_hidden_states
        )

        loss = None
        token_loss = None
        time_token_loss = None
        time_to_visit_loss = None
        token_value_loss = None
        motor_tte_loss = None
        open_vocab_loss = None
        age_at_vs_loss = None
        year_at_vs_loss = None

        if labels is not None:
            # move labels to correct device to enable model parallelism
            labels = labels.to(lm_logits.device)

            if self.config.causal_sfm:
                # Ensure demographic_labels matches the dtype of original labels
                demographic_labels = torch.full(
                    (labels.shape[0], self.config.demographics_size),
                    -100,
                    dtype=labels.dtype,  # Match the original labels' dtype
                    device=labels.device,  # Ensure on the same device
                )
                # Concatenate the demographic labels with the rest of the original labels
                labels = torch.cat(
                    (demographic_labels, labels[:, self.config.demographics_size :]),
                    dim=1,
                )

            # Shift so that tokens < n predict n
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            valid_tokens: torch.BoolTensor = shift_labels != -100
            # Every loss term is a sum over its own predictions divided by this one count, so the
            # total is a per-token negative log-likelihood of the sequence and every prediction of a
            # kind carries the same weight (its *_loss_weight). Dividing a term by its own count
            # instead would up-weight rare predictions such as time tokens by 1 / their frequency.
            total_num_tokens = valid_tokens.sum()
            if (
                self.cehrgpt.config.lab_token_penalty
                and self.cehrgpt.config.lab_token_exists
            ):
                lab_index = torch.isin(
                    shift_labels.view(-1),
                    torch.tensor(self.cehrgpt.config.lab_token_ids).to(
                        lm_logits.device
                    ),
                )
                # Flatten the tokens
                loss_fct = CrossEntropyLoss(reduction="none")
                token_loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                )
                token_loss = torch.where(
                    lab_index,
                    token_loss * self.cehrgpt.config.lab_token_loss_weight,
                    token_loss,
                )
                token_loss = token_loss.sum() / total_num_tokens
            else:
                # Flatten the tokens
                loss_fct = CrossEntropyLoss(reduction="none")
                token_loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                )
                token_loss = token_loss.sum() / total_num_tokens

            loss = (
                token_loss
                * self.cehrgpt.config.next_token_prediction_loss_weight
                * float(not self.config.freeze_cehrgpt_generation_model)
            )

            if self.cehrgpt.config.entropy_penalty:
                # Compute probabilities using softmax
                probs = torch.softmax(shift_logits, dim=-1)
                # Compute negative entropy: sum(p * log(p))
                entropy = torch.sum(
                    probs * torch.log(probs + 1e-9), dim=-1
                )  # Add epsilon for numerical stability
                entropy = torch.where(valid_tokens, entropy, 0)
                # Regularization term: mean entropy scaled by alpha
                entropy_penalty = entropy.sum() / total_num_tokens
                loss += entropy_penalty * self.cehrgpt.config.entropy_penalty_alpha

            if (
                self.config.include_motor_time_to_event
                and motor_hidden_states is not None
                and motor_row_indices is not None
                and motor_col_indices is not None
                and motor_values is not None
                and motor_censor_times is not None
                and motor_tte_task_indicators is not None
                and motor_end_index is not None
            ):
                motor_tte_loss = self.motor_nll_loss(
                    hidden_states=motor_hidden_states,
                    motor_row_indices=motor_row_indices,
                    motor_col_indices=motor_col_indices,
                    motor_values=motor_values,
                    motor_censor_times=motor_censor_times,
                    motor_tte_task_indicators=motor_tte_task_indicators,
                    motor_end_index=motor_end_index,
                )
                motor_tte_loss = replace_nonfinite_loss(
                    motor_tte_loss, "motor_tte_loss", self.motor_tte.parameters()
                )
                loss += motor_tte_loss * self.config.motor_time_to_event_weight

            if self.open_vocab_head is not None:
                if (
                    self.open_vocab_active
                    and linear_prob_hidden_states is not None
                    and motor_tte_task_indicators is not None
                    and motor_censor_times is not None
                    and open_vocab_question_rows is not None
                    and open_vocab_event_rows is not None
                    and open_vocab_event_questions is not None
                    and open_vocab_event_times is not None
                ):
                    open_vocab_loss = self.open_vocab_nll_loss(
                        global_hidden_states=linear_prob_hidden_states,
                        local_hidden_states=hidden_states,
                        motor_tte_task_indicators=motor_tte_task_indicators,
                        motor_censor_times=motor_censor_times,
                        question_rows=open_vocab_question_rows,
                        event_rows=open_vocab_event_rows,
                        event_questions=open_vocab_event_questions,
                        event_times=open_vocab_event_times,
                    )
                    loss += open_vocab_loss * self.config.open_vocab_loss_weight
                elif self.training:
                    # The head is off, but its parameters have to stay in the graph (with a zero
                    # gradient) or distributed data parallel fails on parameters that got no gradient
                    loss = loss + 0.0 * sum(p.sum() for p in self.open_vocab_head.parameters())

            # We add another loss term when use_sub_time_tokenization is enabled, we need to recover the sub time token
            # predictions for year/month/token
            if (
                self.config.use_sub_time_tokenization
                and sub_time_tokens is not None
                and time_token_indicators is not None
            ):
                # Split the last dimensions into three parts
                time_loss_fct = CrossEntropyLoss(reduction="none")
                time_token_logits = self.time_token_lm_head(
                    torch.unflatten(hidden_states, 2, (3, -1))
                )
                shifted_time_token_logits = time_token_logits[
                    ..., :-1, :, :
                ].contiguous()
                shifted_time_token_indicators = (
                    time_token_indicators[..., 1:].contiguous().to(lm_logits.device)
                )
                shifted_time_token_labels = (
                    sub_time_tokens[:, 1:, ...].contiguous().to(lm_logits.device)
                )
                time_token_loss = time_loss_fct(
                    shifted_time_token_logits.view(
                        -1, self.config.time_token_vocab_size
                    ),
                    shifted_time_token_labels.view(-1),
                )
                time_token_loss = torch.where(
                    shifted_time_token_indicators.view(-1, 1).to(torch.bool),
                    time_token_loss.view(-1, 3),
                    0,
                )
                time_token_loss = time_token_loss.sum() / total_num_tokens
                loss += (
                    time_token_loss
                    * self.config.time_token_loss_weight
                    * float(not self.config.freeze_cehrgpt_generation_model)
                )

            if time_to_visits is not None and time_to_visits is not None:
                # Get lambda and k parameters
                lambda_param, k_param = self.tte_head(hidden_states)

                # Perform slicing before tensors are split across GPUs
                shifted_lambda_param = lambda_param[..., :-1, :].contiguous()
                shifted_k_param = k_param[..., :-1, :].contiguous()
                shift_time_to_visits = time_to_visits[..., 1:].contiguous()

                # Move to the same device as lambda_param
                shift_time_to_visits = shift_time_to_visits.to(lambda_param.device)
                time_to_visit_indicator = shift_time_to_visits >= 0
                # Replace the parameters and targets at masked positions with safe values
                # before building the distribution. torch.where on the output alone still
                # back-propagates NaN/inf from the unselected (padding) positions.
                safe_k = torch.where(
                    time_to_visit_indicator,
                    shifted_k_param.squeeze(-1).float(),
                    torch.ones_like(shift_time_to_visits, dtype=torch.float32),
                )
                safe_lambda = torch.where(
                    time_to_visit_indicator,
                    shifted_lambda_param.squeeze(-1).float(),
                    torch.ones_like(shift_time_to_visits, dtype=torch.float32),
                )
                safe_targets = torch.where(
                    time_to_visit_indicator,
                    torch.clamp(shift_time_to_visits.float(), min=1e-3) + 1e-6,
                    torch.ones_like(shift_time_to_visits, dtype=torch.float32),
                )
                # Define the Gamma distribution. Argument validation is off on purpose: with
                # it on, a NaN parameter raises a ValueError here and crashes the run before
                # the non-finite-loss guard below gets a chance to handle it.
                dist = Gamma(safe_k, safe_lambda, validate_args=False)
                # Compute log-probs and apply the time_to_visit_indicator
                log_probs = dist.log_prob(safe_targets)
                log_probs = torch.where(
                    time_to_visit_indicator, log_probs, torch.zeros_like(log_probs)
                )
                time_to_visit_loss = -log_probs.sum() / total_num_tokens
                time_to_visit_loss = replace_nonfinite_loss(
                    time_to_visit_loss, "time_to_visit_loss", self.tte_head.parameters()
                )
                # Compute the loss
                loss += (
                    time_to_visit_loss
                    * self.config.time_to_visit_loss_weight
                    * float(not self.config.freeze_cehrgpt_generation_model)
                )

            if (
                self.cehrgpt.include_values
                and true_values is not None
                and true_value_indicators is not None
            ):
                true_values = true_values.to(lm_logits.device)
                shift_value_logits = self.compute_next_value_logits(
                    hidden_states[:, :-1, :], input_ids[:, 1:]
                )
                # Position t predicts the value of token t+1, so the mask comes from t+1 as well.
                # Taking it from t would skip every value whose previous token has none, such as
                # the first lab of a panel.
                shift_value_indicators = (
                    true_value_indicators[..., 1:].contiguous().to(lm_logits.device)
                )
                shift_next_values = true_values[..., 1:].contiguous()
                value_loss_fct = CrossEntropyLoss(reduction="none")
                token_value_loss = value_loss_fct(
                    shift_value_logits.reshape(-1, shift_value_logits.size(-1)),
                    shift_next_values.view(-1),
                )
                token_value_loss = torch.where(
                    shift_value_indicators.view(-1), token_value_loss, 0
                )
                token_value_loss = token_value_loss.sum() / total_num_tokens
                loss += (
                    token_value_loss
                    * self.config.value_prediction_loss_weight
                    * float(not self.config.freeze_cehrgpt_generation_model)
                )

            if (
                self.config.include_age_at_vs_prediction
                and age_reconstruction is not None
            ):
                age_logits = self.age_at_vs_head(hidden_states)
                age_loss_fct = CrossEntropyLoss(ignore_index=-100, reduction="sum")
                age_at_vs_loss = age_loss_fct(
                    age_logits.view(-1, self.config.age_at_vs_vocab_size),
                    age_reconstruction.view(-1),
                ) / total_num_tokens
                loss += (
                    age_at_vs_loss
                    * self.config.age_at_vs_prediction_loss_weight
                    * float(not self.config.freeze_cehrgpt_generation_model)
                )

            if (
                self.config.include_year_at_vs_prediction
                and year_reconstruction is not None
            ):
                year_logits = self.year_at_vs_head(hidden_states)
                year_loss_fct = CrossEntropyLoss(ignore_index=-100, reduction="sum")
                year_at_vs_loss = year_loss_fct(
                    year_logits.view(-1, self.config.year_at_vs_vocab_size),
                    year_reconstruction.view(-1),
                ) / total_num_tokens
                loss += (
                    year_at_vs_loss
                    * self.config.year_at_vs_prediction_loss_weight
                    * float(not self.config.freeze_cehrgpt_generation_model)
                )

            # Last line of defence: whatever produced a NaN/inf (activations, any loss term),
            # skip this step's update instead of letting it poison the weights.
            loss = replace_nonfinite_loss(loss, "loss", self.parameters())

        if not return_dict:
            output = (lm_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return CehrGptCausalLMOutput(
            loss=loss,
            logits=lm_logits,
            value_indicators=value_indicators,
            # The value head needs the next token, which is only known once it is sampled,
            # so generation calls compute_next_value_logits on these hidden states
            value_hidden_states=(
                logits_hidden_states if self.cehrgpt.include_values else None
            ),
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            linear_prob_hidden_states=linear_prob_hidden_states,
            attentions=transformer_outputs.attentions,
            token_loss=token_loss,
            time_token_loss=time_token_loss,
            time_to_visit_loss=time_to_visit_loss,
            token_value_loss=token_value_loss,
            motor_tte_loss=motor_tte_loss,
            open_vocab_loss=open_vocab_loss,
            age_at_vs_loss=age_at_vs_loss,
            year_at_vs_loss=year_at_vs_loss,
        )

    @staticmethod
    def _reorder_cache(
        past_key_values: Tuple[Tuple[torch.Tensor]], beam_idx: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor]]:
        """
        This function is used to re-order the `past_key_values` cache if [`~PreTrainedModel.beam_search`] or.

        [`~PreTrainedModel.beam_sample`] is called. This is required to match `past_key_values` with the correct
        beam_idx at every generation step.
        """
        return tuple(
            tuple(
                past_state.index_select(0, beam_idx.to(past_state.device))
                for past_state in layer_past
            )
            for layer_past in past_key_values
        )

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool,
        streamer: Optional["BaseStreamer"],
        logits_warper: Optional[LogitsProcessorList],
        **model_kwargs,
    ) -> Union[CehrGptGenerateDecoderOnlyOutput, torch.LongTensor]:
        # `generate` resolves missing special tokens (for example, using EOS as
        # padding) without mutating the public integer config fields. Consume the
        # prepared tensors so checkpoints with no explicit pad_token_id still work.
        pad_token_id = generation_config._pad_token_tensor
        eos_token_id_tensor = generation_config._eos_token_tensor
        do_sample = generation_config.do_sample
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        return_dict_in_generate = generation_config.return_dict_in_generate

        if "cehrgpt_tokenizer" not in model_kwargs:
            raise RuntimeError(
                "The cehr-gpt tokenizer must be provided to the "
                "model.generate(..., cehrgpt_tokenizer=cehrgpt_tokenizer)"
            )

        # Remove this from the model_kwargs and will pass it to other functions explicitly
        cehrgpt_tokenizer = model_kwargs.pop("cehrgpt_tokenizer")

        # generate(prompt_prefill=...) continues a prompt from what an earlier generation of
        # the same prompt computed, returned by generate(return_prompt_prefill=True): the
        # logits of the first new token and the KV cache of the prompt. The first decoding
        # step then uses those very numbers instead of running the model on the prompt, so
        # it is identical to the step of the generation they come from.
        prompt_prefill = model_kwargs.pop("prompt_prefill", None)
        return_prompt_prefill = model_kwargs.pop("return_prompt_prefill", False)
        # generate(static_kv_cache=True) keeps the keys and values of the attention layers in
        # memory allocated once for the longest sequence, instead of copying all of them at
        # every decoding step to append a token. The numbers are the same. Used where it
        # applies, see _can_use_static_kv_cache; past_key_values is then not returned.
        static_kv_cache = model_kwargs.pop("static_kv_cache", False)
        # generate(drop_finished_sequences=True) stops running the model on the sequences that
        # are finished (end token, stopping criteria), which otherwise go through every layer
        # as padding until the last sequence of the batch finishes. The tokens are still
        # sampled for the whole batch, so that every sequence draws the random numbers it
        # would draw without it: the sequences are the same wherever the model computes the
        # same numbers on a batch of fewer rows. bfloat16 flash attention does not: on a GPU
        # the next-token probabilities of a batch of fewer rows were up to about 0.01 (total
        # variation) from the ones of the whole batch at the step they first differed, and
        # the sequences are then other sequences. past_key_values is not returned.
        drop_finished_sequences = model_kwargs.pop("drop_finished_sequences", False)
        if drop_finished_sequences and (
            output_scores
            or output_logits
            or output_attentions
            or output_hidden_states
            or streamer is not None
            or synced_gpus
        ):
            raise ValueError(
                "drop_finished_sequences has no scores, logits, attentions or hidden states "
                "for the sequences it drops, and does not support a streamer or synced_gpus"
            )
        returned_prompt_prefill = None
        if (prompt_prefill is not None or return_prompt_prefill) and (
            self.cehrgpt.config.causal_sfm
        ):
            raise ValueError(
                "prompt_prefill cannot be used with causal_sfm, every sequence has its own "
                "random vector in the prompt"
            )
        if prompt_prefill is not None:
            if model_kwargs.get("past_key_values") is not None:
                raise ValueError("prompt_prefill and past_key_values are exclusive")
            if output_attentions or output_hidden_states:
                raise ValueError(
                    "prompt_prefill has no attentions or hidden states of the prompt to return"
                )

        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = (
            () if (return_dict_in_generate and output_attentions) else None
        )
        cross_attentions = (
            () if (return_dict_in_generate and output_attentions) else None
        )
        decoder_hidden_states = (
            () if (return_dict_in_generate and output_hidden_states) else None
        )

        # keep track of which sequences are already finished
        batch_size, cur_len = input_ids.shape
        model_kwargs["attention_mask"] = (
            input_ids != pad_token_id
            if pad_token_id is not None
            else torch.ones_like(input_ids, dtype=torch.bool)
        )
        if "inputs_embeds" in model_kwargs:
            cur_len = model_kwargs["inputs_embeds"].shape[1]
        this_peer_finished = False
        unfinished_sequences = torch.ones(
            batch_size, dtype=torch.long, device=input_ids.device
        )
        model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)
        # Getting the lab token ids
        lab_token_ids = torch.tensor(
            cehrgpt_tokenizer.lab_token_ids,
            dtype=torch.int32,
            device=input_ids.device,
        )
        if model_kwargs.get("value_indicators", None) is not None:
            value_indicators = model_kwargs.get("value_indicators")
        else:
            value_indicators = torch.zeros_like(input_ids).to(torch.bool)

        if model_kwargs.get("values", None) is not None:
            values = model_kwargs.get("values")
        else:
            values = torch.zeros_like(
                input_ids,
                dtype=torch.int32,
            )
        # Generate initial random_vectors
        if self.cehrgpt.config.causal_sfm:
            model_kwargs["random_vectors"] = torch.rand(
                [batch_size, 1, self.cehrgpt.embed_dim],
                dtype=(
                    torch.bfloat16 if is_flash_attn_2_available() else torch.float32
                ),
                device=input_ids.device,
            )
        else:
            model_kwargs["random_vectors"] = None
        model_kwargs["value_indicators"] = value_indicators
        model_kwargs["values"] = values

        # Keep generated time and age state on the accelerator when the model
        # consumes ages. The previous implementation decoded every sampled token
        # on CPU, updated a NumPy array, rebuilt the entire growing age history,
        # and copied it back to the GPU at every decoding step.
        track_ages_override = self._generation_track_ages_override
        track_ages = (
            getattr(self.cehrgpt.config, "apply_rotary", False)
            if track_ages_override is None
            else track_ages_override
        )
        if track_ages:
            time_delta_lookup = self._get_generation_time_delta_lookup(
                cehrgpt_tokenizer, input_ids.device
            )
            batched_time_delta = torch.zeros(
                batch_size, dtype=torch.float32, device=input_ids.device
            )
            batched_ages = model_kwargs.get("ages", None)
            if batched_ages is None:
                # generate(num_return_sequences=N) repeats one prompt N times, whose ages
                # are then decoded once rather than N times
                rows_are_identical = torch.equal(
                    input_ids, input_ids[:1].expand_as(input_ids)
                )
                rows_to_decode = input_ids[:1] if rows_are_identical else input_ids
                batched_ages = []
                for token_ids in rows_to_decode.detach().cpu():
                    concept_ids = cehrgpt_tokenizer.decode(
                        token_ids.numpy(), skip_special_tokens=False
                    )
                    batched_ages.append(construct_age_sequence(concept_ids))
                batched_ages = torch.as_tensor(
                    np.asarray(batched_ages), device=input_ids.device
                )
                if rows_are_identical:
                    batched_ages = batched_ages.repeat(batch_size, 1)
            else:
                batched_ages = batched_ages.to(input_ids.device)
            base_ages = batched_ages[:, -1]
            model_kwargs["ages"] = batched_ages
        else:
            time_delta_lookup = None
            batched_time_delta = None
            batched_ages = None
            base_ages = None
            model_kwargs["ages"] = None

        # A prefill stands for one prompt: the one every row of this generation must have, and,
        # when it is reused, the one it was computed from. Checked on the tokens and the values
        # themselves, a prompt of the same length would otherwise be continued with the logits
        # and the KV cache of another one.
        prompt_rows = {
            "input_ids": input_ids,
            "value_indicators": value_indicators,
            "values": values,
            "ages": batched_ages,
        }
        if prompt_prefill is not None or return_prompt_prefill:
            for name, rows in prompt_rows.items():
                if rows is not None and not torch.equal(
                    rows, rows[:1].expand_as(rows)
                ):
                    raise ValueError(
                        f"prompt_prefill needs every sequence to start from the same prompt, "
                        f"the {name} differ"
                    )
        if prompt_prefill is not None:
            for name, rows in prompt_rows.items():
                expected = prompt_prefill["prompt"][name]
                if (rows is None) != (expected is None) or (
                    rows is not None
                    and (
                        rows.shape[1:] != expected.shape[1:]
                        or not torch.equal(rows[:1], expected.to(rows.device))
                    )
                ):
                    raise ValueError(
                        f"prompt_prefill was computed from another prompt, the {name} differ"
                    )

        # `generate(num_return_sequences=N)` expands one prompt to N identical
        # rows before entering this sampling loop.  In eval mode, and without
        # the per-sequence causal-SFM random vector, prefill that shared prompt
        # once and broadcast its KV cache instead of doing N identical prefills.
        share_prompt_prefill = (
            self._can_share_generation_prompt_prefill()
            and batch_size > 1
            and not self.training
            and not self.cehrgpt.config.causal_sfm
            # Flash Attention selects batch-dependent kernels.  On the production
            # BF16 checkpoint, a one-row prefill changed the next-token distribution
            # relative to the legacy repeated-batch prefill, so only use this exact
            # optimization on attention implementations covered by the differential
            # equivalence test.
            and model_kwargs.get("use_cache", False)
            and not output_attentions
            and not output_hidden_states
            and model_kwargs.get("past_key_values") is None
            and torch.equal(input_ids, input_ids[:1].expand_as(input_ids))
            and (
                batched_ages is None
                or torch.equal(batched_ages, batched_ages[:1].expand_as(batched_ages))
            )
            and torch.equal(
                value_indicators,
                value_indicators[:1].expand_as(value_indicators),
            )
            and torch.equal(values, values[:1].expand_as(values))
        )
        prompt_prefilled = False
        use_static_kv_cache = static_kv_cache and self._can_use_static_kv_cache(
            model_kwargs, output_attentions or output_hidden_states
        )
        # The rows of the batch the model still runs on, None for all of them
        active_rows = None
        past_key_values_returned = not use_static_kv_cache

        while self._has_unfinished_sequences(
            this_peer_finished, synced_gpus, device=input_ids.device
        ):
            # prepare model inputs
            model_inputs = self.prepare_inputs_for_generation(
                input_ids, cehrgpt_tokenizer, **model_kwargs
            )
            if active_rows is not None:
                # The KV cache only has the active rows, the inputs are for the whole batch
                model_inputs = {
                    key: (
                        value.index_select(0, active_rows)
                        if isinstance(value, torch.Tensor)
                        and value.ndim > 0
                        and value.shape[0] == batch_size
                        else value
                    )
                    for key, value in model_inputs.items()
                }

            # forward pass to get next token
            if prompt_prefill is not None and not prompt_prefilled:
                # The rows of the logits are cloned: they are processed row by row below
                outputs = CehrGptCausalLMOutput(
                    logits=prompt_prefill["logits"]
                    .expand(batch_size, -1, -1)
                    .clone(),
                    value_hidden_states=(
                        prompt_prefill["value_hidden_states"].expand(batch_size, -1, -1)
                        if prompt_prefill["value_hidden_states"] is not None
                        else None
                    ),
                    past_key_values=tuple(
                        tuple(
                            state.expand(batch_size, *state.shape[1:])
                            for state in layer_past
                        )
                        for layer_past in prompt_prefill["past_key_values"]
                    ),
                )
                prompt_prefilled = True
            elif share_prompt_prefill and not prompt_prefilled:
                single_inputs = {
                    key: (
                        value[:1]
                        if isinstance(value, torch.Tensor)
                        and value.ndim > 0
                        and value.shape[0] == batch_size
                        else value
                    )
                    for key, value in model_inputs.items()
                }
                outputs = self(
                    **single_inputs,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                )
                outputs.logits = outputs.logits.expand(batch_size, -1, -1)
                if outputs.value_hidden_states is not None:
                    outputs.value_hidden_states = outputs.value_hidden_states.expand(
                        batch_size, -1, -1
                    )
                outputs.past_key_values = tuple(
                    tuple(
                        state.expand(batch_size, *state.shape[1:])
                        for state in layer_past
                    )
                    for layer_past in outputs.past_key_values
                )
                prompt_prefilled = True
            else:
                outputs = self(
                    **model_inputs,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                )

            if synced_gpus and this_peer_finished:
                continue  # don't waste resources running the code we don't need

            if (
                return_prompt_prefill
                and returned_prompt_prefill is None
                and prompt_prefill is None
                and outputs.past_key_values is not None
                and input_ids.shape[1] == cur_len
            ):
                # The sequences share the prompt, so the first row stands for all of them.
                # Copied, so the rest of this generation can be freed.
                returned_prompt_prefill = {
                    "prompt": {
                        name: rows[:1].clone() if rows is not None else None
                        for name, rows in prompt_rows.items()
                    },
                    "logits": outputs.logits[:1, -1:].clone(),
                    "value_hidden_states": (
                        outputs.value_hidden_states[:1, -1:].clone()
                        if outputs.value_hidden_states is not None
                        else None
                    ),
                    "past_key_values": tuple(
                        tuple(state[:1].clone() for state in layer_past)
                        for layer_past in outputs.past_key_values
                    ),
                }

            next_token_logits = outputs.logits[:, -1, :]

            # pre-process distribution
            active_input_ids = (
                input_ids
                if active_rows is None
                else input_ids.index_select(0, active_rows)
            )
            next_token_scores = logits_processor(active_input_ids, next_token_logits)
            if do_sample:
                if logits_warper is None:
                    raise ValueError(
                        "Sampling requires a LogitsProcessorList logits_warper"
                    )
                next_token_scores = logits_warper(active_input_ids, next_token_scores)

            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,)
                        if self.config.is_encoder_decoder
                        else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                # Sampled for the whole batch: the random numbers a row draws depend on its
                # position in the batch, so an active row samples what it would sample if the
                # finished rows were still there. A finished row gets a padding token below.
                probs = self._scatter_active_rows(probs, active_rows, batch_size)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)
                if active_rows is not None:
                    next_tokens = next_tokens.new_zeros(batch_size).index_copy_(
                        0, active_rows, next_tokens
                    )

            if track_ages:
                batched_time_delta.add_(time_delta_lookup[next_tokens])
                next_age = (
                    base_ages
                    + torch.div(batched_time_delta, 365, rounding_mode="floor").to(
                        base_ages.dtype
                    )
                ).unsqueeze(-1)
                # With a populated KV cache the next forward pass consumes one token,
                # so it only needs the age for that token rather than the full history.
                model_kwargs["ages"] = next_age

            # finished sentences should have their next token be a padding token. Without an
            # eos token the sequences a stopping criteria finished keep being generated, unless
            # they are dropped: then nothing is generated for them, and they are padded too.
            if eos_token_id_tensor is not None or drop_finished_sequences:
                if pad_token_id is None:
                    raise ValueError(
                        "If `eos_token_id` is defined or drop_finished_sequences is set, make "
                        "sure that `pad_token_id` is defined."
                    )
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (
                    1 - unfinished_sequences
                )

            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)

            if self.cehrgpt.include_values:
                next_value_indicators = torch.isin(
                    next_tokens, lab_token_ids
                )
                next_value_logits = self.compute_next_value_logits(
                    outputs.value_hidden_states[:, -1],
                    (
                        next_tokens
                        if active_rows is None
                        else next_tokens.index_select(0, active_rows)
                    ),
                )
                # sample, for the whole batch like the tokens
                next_value_probs = nn.functional.softmax(next_value_logits, dim=-1)
                next_value_probs = self._scatter_active_rows(
                    next_value_probs, active_rows, batch_size
                )
                next_value_tokens = torch.multinomial(next_value_probs, num_samples=1)

                # update value_indicators
                value_indicators = torch.cat(
                    [value_indicators, next_value_indicators[:, None]], dim=-1
                )

                # update values
                values = torch.cat([values, next_value_tokens], dim=-1)

                model_kwargs["value_indicators"] = value_indicators
                model_kwargs["values"] = values

            if streamer is not None:
                streamer.put(next_tokens.cpu())

            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )

            if (
                use_static_kv_cache
                and model_kwargs.get("past_key_values") is not None
                and not isinstance(
                    model_kwargs["past_key_values"][0], StaticKeyValueCache
                )
            ):
                # After the first step, which gave the KV cache of the prompt
                model_kwargs["past_key_values"] = tuple(
                    StaticKeyValueCache.from_key_value(
                        key,
                        value,
                        capacity=max(generation_config.max_length, key.shape[-2] + 1),
                        dtype=torch.bfloat16,
                    )
                    for key, value in model_kwargs["past_key_values"]
                )

            # if eos_token was found in one sentence, set sentence to finished
            if eos_token_id_tensor is not None:
                unfinished_sequences = unfinished_sequences.mul(
                    next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                    .ne(eos_token_id_tensor.unsqueeze(1))
                    .prod(dim=0)
                )

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(
                input_ids, scores
            )
            this_peer_finished = unfinished_sequences.max() == 0

            if drop_finished_sequences and not this_peer_finished:
                current_rows = (
                    active_rows
                    if active_rows is not None
                    else torch.arange(batch_size, device=input_ids.device)
                )
                still_running = unfinished_sequences.index_select(0, current_rows).bool()
                if not bool(still_running.all()):
                    kept = still_running.nonzero().squeeze(1)
                    active_rows = current_rows.index_select(0, kept)
                    past_key_values_returned = False
                    if model_kwargs.get("past_key_values") is not None:
                        model_kwargs["past_key_values"] = tuple(
                            (
                                layer_past.select_rows(kept)
                                if isinstance(layer_past, StaticKeyValueCache)
                                else tuple(
                                    state.index_select(0, kept) for state in layer_past
                                )
                            )
                            for layer_past in model_kwargs["past_key_values"]
                        )

        if streamer is not None:
            streamer.end()

        return CehrGptGenerateDecoderOnlyOutput(
            sequences=input_ids,
            sequence_val_masks=(
                value_indicators.to(torch.bool) if self.cehrgpt.include_values else None
            ),
            sequence_vals=(values if self.cehrgpt.include_values else None),
            scores=scores,
            logits=raw_logits,
            attentions=decoder_attentions,
            hidden_states=decoder_hidden_states,
            past_key_values=(
                model_kwargs.get("past_key_values")
                if past_key_values_returned
                else None
            ),
            prompt_prefill=returned_prompt_prefill,
        )


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce_loss = f.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_term = (1 - pt) ** self.gamma
        loss = self.alpha * focal_term * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class CehrGptForClassification(CEHRGPTPreTrainedModel):
    _keep_in_fp32_modules = ["age_batch_norm", "dense_layer", "classifier"]

    def __init__(self, config: CEHRGPTConfig):
        super().__init__(config)

        self.cehrgpt = CEHRGPT2Model(config)
        self.age_batch_norm = torch.nn.BatchNorm1d(1)

        # Workaround
        self.age_batch_norm.weight.data = self.age_batch_norm.weight.data.float()
        self.age_batch_norm.bias.data = self.age_batch_norm.bias.data.float()

        self.dropout = nn.Dropout(config.summary_first_dropout)
        self.dense_layer = nn.Linear(config.hidden_size + 1, config.hidden_size // 2)
        self.dense_dropout = nn.Dropout(config.summary_first_dropout)
        self.classifier = nn.Linear(config.hidden_size // 2, 1)

        # Model parallel
        self.model_parallel = False
        self.device_map = None
        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def resize_position_embeddings(self, new_num_position_embeddings: Optional[int]):
        return self.cehrgpt.resize_position_embeddings(new_num_position_embeddings)

    def _apply_age_norm(
        self,
        age_at_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Applies batch normalization to the input age tensor.

        If the batch contains more than one example,
        standard batch normalization is applied. If the batch size is 1, batch normalization is applied
        without updating the running statistics, ensuring that the normalization uses the stored running
        mean and variance without modification.

        Args:
            age_at_index (torch.FloatTensor): A tensor containing the age values to normalize.
            The tensor has shape `(batch_size, num_features)` where `batch_size` is the number of samples in the batch.

        Returns:
            torch.FloatTensor: A tensor with the normalized age values.
        """
        if age_at_index.shape[0] > 1:
            normalized_age = self.age_batch_norm(age_at_index.float())
        else:
            self.age_batch_norm.eval()
            # Apply batch norm without updating running stats
            with (
                torch.no_grad(),
            ):  # Prevent tracking gradients, since we don't want to update anything
                normalized_age = self.age_batch_norm(age_at_index)
            # Optionally, set the layer back to training mode if needed later
            self.age_batch_norm.train()
        return normalized_age

    def forward(
        self,
        input_ids: Optional[torch.LongTensor],
        age_at_index: torch.FloatTensor,
        classifier_label: Optional[torch.FloatTensor],
        value_indicators: Optional[torch.BoolTensor] = None,
        values: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        ages: Optional[torch.FloatTensor] = None,
        epoch_times: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> CehrGptSequenceClassifierOutput:

        cehrgpt_output = self.cehrgpt(
            input_ids=input_ids,
            value_indicators=value_indicators,
            values=values,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            head_mask=head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            position_ids=ages,
        )

        if is_sample_pack(attention_mask):
            features = extract_features_from_packed_sequence(
                cehrgpt_output.last_hidden_state, attention_mask
            )
            assert features.shape[1] == classifier_label.shape[1], (
                "the length of the features need to be the same as the length of classifier_label. "
                f"features.shape[1]: {features.shape[1]}, "
                f"classifier_label.shape[1]: {classifier_label.shape[1]}"
            )
            assert features.shape[1] == age_at_index.shape[1], (
                "the length of the features need to be the same as the length of age_at_index. "
                f"features.shape[1]: {features.shape[1]}, "
                f"age_at_index.shape[1]: {age_at_index.shape[1]}"
            )
            num_samples = age_at_index.shape[1]
            features = features.view((num_samples, -1))
            classifier_label = classifier_label.view((num_samples, -1))
            with torch.autocast(device_type="cuda", enabled=False):
                normalized_age = self._apply_age_norm(
                    age_at_index.view((num_samples, 1))
                )
        else:
            features = cehrgpt_output.last_hidden_state[..., -1, :]
            # Disable autocasting for precision-sensitive operations
            with torch.autocast(device_type="cuda", enabled=False):
                normalized_age = self._apply_age_norm(age_at_index)

        # In case the model is in bfloat16
        if features.dtype != normalized_age.dtype:
            normalized_age = normalized_age.to(features.dtype)

        # In fine-tuning, the sequences are left-padded, so we use the last element as the pooler
        next_input = self.dropout(features)
        next_input = torch.cat([next_input, normalized_age], dim=1)
        next_input = self.dense_layer(next_input)
        next_input = nn.functional.relu(next_input)
        next_input = self.dense_dropout(next_input)
        logits = self.classifier(next_input)

        loss = None
        if classifier_label is not None:
            if self.config.class_weights:
                class_weights = torch.tensor(
                    [self.config.class_weights[1] / self.config.class_weights[0]],
                    dtype=torch.float32,
                ).to(logits.device)
            else:
                class_weights = None
            loss_fct = nn.BCEWithLogitsLoss(pos_weight=class_weights)
            loss = loss_fct(logits, classifier_label)

        return CehrGptSequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=cehrgpt_output.last_hidden_state,
            attentions=cehrgpt_output.attentions,
        )

    def parallelize(self, device_map=None):
        self.cehrgpt.parallelize(device_map=device_map)

    def deparallelize(self):
        self.cehrgpt.deparallelize()
