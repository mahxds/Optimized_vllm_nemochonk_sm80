# SPDX-License-Identifier: Apache-2.0
"""Split-K for small-M GEMMs without a second kernel.

At decode batch sizes a weight a few MB in size spreads over too few CTAs to
stream it; splitting K fixes that. Each split stores an fp32 partial, and the
last CTA of a column tile to finish, counted in a per-layer zeroed int32 tensor
of `num_tiles` entries, sums the partials in split order (deterministic), writes
the output and resets its counter, so the counters stay valid under CUDA graphs.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def store_split_k(
    acc,
    y_ptr,
    y_offs,
    partial_ptr,
    partial_offs,
    count_ptr,
    partial_stride,
    mask,
    SPLIT: tl.constexpr,
):
    """Store split `program_id(1)` of tile `program_id(0)`'s fp32 `acc`."""
    if SPLIT == 1:
        tl.store(y_ptr + y_offs, acc.to(y_ptr.dtype.element_ty), mask=mask)
    else:
        pid_n = tl.program_id(0)
        partial_ptr += partial_offs
        tl.store(partial_ptr + tl.program_id(1) * partial_stride, acc, mask=mask)
        if tl.atomic_add(count_ptr + pid_n, 1, sem="acq_rel") == SPLIT - 1:
            acc = tl.zeros_like(acc)
            for j in range(SPLIT):
                acc += tl.load(
                    partial_ptr + j * partial_stride,
                    mask=mask,
                    other=0.0,
                    cache_modifier=".cg",
                )
            tl.store(y_ptr + y_offs, acc.to(y_ptr.dtype.element_ty), mask=mask)
            tl.atomic_xchg(count_ptr + pid_n, 0)


def partials(split: int, block_m: int, n: int, device: torch.device) -> torch.Tensor:
    """Workspace for `split` [block_m, n] fp32 partials (stride block_m * n)."""
    return torch.empty(split * block_m * n, dtype=torch.float32, device=device)


def block_m(m: int) -> int:
    return max(16, triton.next_power_of_2(m))
