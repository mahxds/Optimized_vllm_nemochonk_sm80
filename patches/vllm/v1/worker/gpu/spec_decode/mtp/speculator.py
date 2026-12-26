# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import _ngram_scan_kernel
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


@triton.jit
def _ngram_finalize_hybrid_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    drafts_ptr,  # *int64  [B, K]  (output, -1 on miss)
    L,
    N_BLOCKS,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    N_BLOCKS_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1
    NB = tl.cast(N_BLOCKS, tl.int64)

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)

    nb_iota = tl.arange(0, N_BLOCKS_PO2).to(tl.int64)
    nb_in_range = nb_iota < NB
    block_scores = tl.load(
        scratch_ptr + b * scratch_stride + nb_iota,
        mask=nb_in_range,
        other=0,
    )
    score = tl.max(block_scores, axis=0)

    seq_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)

    has_match = score > 0
    s1 = score - 1
    best_n = tl.where(has_match, s1 // Lp1, tl.zeros_like(s1))
    best_pos = tl.where(has_match, s1 - best_n * Lp1, tl.zeros_like(s1))
    draft_start = tl.where(has_match, best_pos + best_n, tl.zeros_like(s1))

    tokens_avail = tl.maximum(seq_len - draft_start, 0)
    write_ok = (num_sampled > 0) & has_match

    row_off = req_state_idx * token_ids_stride
    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_in_range = k_iota < K
    gather_idx = tl.minimum(draft_start + k_iota, tl.cast(L, tl.int64) - 1)
    slot_valid = (k_iota < tokens_avail) & write_ok & k_in_range
    gathered = tl.load(
        token_ids_ptr + row_off + gather_idx,
        mask=slot_valid,
        other=-1,
    ).to(tl.int64)
    out = tl.where(slot_valid, gathered, -1)
    tl.store(drafts_ptr + b * K + k_iota, out, mask=k_in_range)



@triton.jit
def _draft_min_p_pre_temp_kernel(
    logits_ptr,
    logits_stride,
    idx_mapping_ptr,
    temp_ptr,
    min_p_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(idx_mapping_ptr + token_idx)
    if req_state_idx < 0:
        return
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if min_p <= 0.0 or temp <= 1e-5:
        return

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        vals = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(vals, axis=0))

    threshold = max_val + temp * tl.log(min_p)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        vals = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        masked = tl.where(vals.to(tl.float32) < threshold, float("-inf"), vals.to(tl.float32))
        tl.store(
            logits_ptr + token_idx * logits_stride + block,
            masked.to(logits_ptr.dtype.element_ty),
            mask=mask,
        )


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState | None = None,
    ):
        super().__init__(vllm_config, device)
        self._ngram_enabled = False
        self._req_states = req_states
        if (
            os.environ.get("VLLM_MTP_NGRAM_LOOKUP", "0") == "1"
            and req_states is not None
            and HAS_TRITON
            and self.num_speculative_steps > 0
        ):
            def _parse_ngram_env(var_name: str, default: int) -> int:
                raw = os.environ.get(var_name)
                if raw is None or raw.strip() == "":
                    return default
                try:
                    return int(raw.strip())
                except ValueError:
                    logger.warning(
                        "Invalid %s=%r; falling back to default %d.",
                        var_name,
                        raw,
                        default,
                    )
                    return default

            self._ngram_min_n = max(1, min(64, _parse_ngram_env("VLLM_MTP_NGRAM_MIN", 3)))
            self._ngram_max_n = max(
                self._ngram_min_n,
                min(64, _parse_ngram_env("VLLM_MTP_NGRAM_MAX", 5)),
            )
            L = vllm_config.model_config.max_model_len
            self._ngram_max_model_len = L
            if L >= 1024:
                self._ngram_block_l = 256
            elif L >= 256:
                self._ngram_block_l = 128
            elif L >= 64:
                self._ngram_block_l = 64
            else:
                self._ngram_block_l = max(16, triton.next_power_of_2(max(L, 1)))
            self._ngram_n_blocks = triton.cdiv(L, self._ngram_block_l)
            self._ngram_scratch = torch.zeros(
                (self.max_num_reqs, self._ngram_n_blocks),
                dtype=torch.int64,
                device=device,
            )
            self._ngram_drafts = torch.full(
                (self.max_num_reqs, self.num_speculative_steps),
                -1,
                dtype=torch.int64,
                device=device,
            )
            self._ngram_enabled = True
            logger.info(
                "MTPSpeculator: GPU N-Gram lookup enabled (min_n=%d, max_n=%d, "
                "K=%d, n_blocks=%d, block_l=%d)",
                self._ngram_min_n,
                self._ngram_max_n,
                self.num_speculative_steps,
                self._ngram_n_blocks,
                self._ngram_block_l,
            )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        mtp_drafts = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        if (
            not self._ngram_enabled
            or dummy_run
            or is_profile
            or self.draft_logits is not None
        ):
            return mtp_drafts

        k_eff = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else num_speculative_tokens
        )
        num_reqs = input_batch.num_reqs
        if k_eff <= 0 or num_reqs <= 0:
            return mtp_drafts

        req_states = self._req_states
        assert req_states is not None
        token_ids = req_states.all_token_ids.gpu
        idx_mapping = input_batch.idx_mapping

        ub = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
        if ub is None:
            max_seq = self._ngram_max_model_len
        elif isinstance(ub, torch.Tensor):
            max_seq = (
                int(ub.max().item())
                if ub.numel() > 0
                else self._ngram_max_model_len
            )
        else:
            max_seq = int(ub)
        if max_seq <= 0:
            max_seq = self._ngram_max_model_len
        eff_len = min(
            max_seq + self.num_speculative_steps + 2, self._ngram_max_model_len
        )
        n_blocks = max(1, triton.cdiv(eff_len, self._ngram_block_l))
        n_blocks_po2 = max(16, triton.next_power_of_2(n_blocks))

        _ngram_scan_kernel[(num_reqs, n_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            self._ngram_scratch,
            self._ngram_scratch.stride(0),
            self._ngram_max_model_len,
            self._ngram_min_n,
            self._ngram_max_n,
            max(1, triton.next_power_of_2(self._ngram_max_n)),
            self._ngram_block_l,
            num_warps=4,
            num_stages=2,
        )
        _ngram_finalize_hybrid_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            self._ngram_scratch,
            self._ngram_scratch.stride(0),
            self._ngram_drafts,
            self._ngram_max_model_len,
            n_blocks,
            self.num_speculative_steps,
            max(1, triton.next_power_of_2(self.num_speculative_steps)),
            n_blocks_po2,
            num_warps=2,
            num_stages=1,
        )
        ng = self._ngram_drafts[:num_reqs]
        merged = torch.where(ng >= 0, ng.to(mtp_drafts.dtype), mtp_drafts)
        self.draft_tokens[:num_reqs].copy_(merged)
        return self.draft_tokens[:num_reqs]

    def draft_logits_spec(self, vllm_config):
        # Match fast draft head output dtype (bfloat16 on BF16 models) to avoid
        # gumbel_sample dtype mismatch and halve draft-logit cache bandwidth.
        return vllm_config.model_config.dtype, 0.0

    def compute_draft_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int
    ) -> torch.Tensor:
        logits = super().compute_draft_logits(hidden_states, spec_step_idx)
        if self.draft_logits is not None and logits.dtype != self.draft_logits.values.dtype:
            logits = logits.to(self.draft_logits.values.dtype)
        return logits

    def sample_draft(
        self,
        hidden_states: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_step: torch.Tensor,
        draft_logits,
        spec_step_idx: int = 0,
        num_steps: int = 1,
    ) -> torch.Tensor:
        min_p_gpu = getattr(self, "_draft_min_p_gpu", None)
        if draft_logits is not None and min_p_gpu is not None and self.draft_watermarker is None:
            from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
            logits = self.compute_draft_logits(hidden_states, spec_step_idx)
            num_tokens, vocab_size = logits.shape
            _draft_min_p_pre_temp_kernel[(num_tokens,)](
                logits,
                logits.stride(0),
                idx_mapping,
                temperature,
                min_p_gpu,
                vocab_size,
                BLOCK_SIZE=2048,
                num_warps=8,
            )
            sampled = gumbel_sample(
                logits,
                idx_mapping,
                temperature,
                seeds,
                sample_src_positions,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=draft_logits.values,
                logits_cache_col=draft_step,
                use_fp64=self.use_fp64_gumbel,
                logits_cache_row_mapping=draft_logits.row_mapping,
            )
            self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
            return sampled
        return super().sample_draft(
            hidden_states,
            sample_src_positions,
            idx_mapping,
            temperature,
            seeds,
            draft_step,
            draft_logits,
            spec_step_idx=spec_step_idx,
            num_steps=num_steps,
        )
