# SPDX-License-Identifier: Apache-2.0
"""MXFP8 linear layers on sm80.

Narrow weights, in the checkpoint layout: up to 32 rows a split-K Triton GEMM
(Marlin cannot get below 10-15 us on 2-6 MB weights; splitting K, `split_k.py`,
gives enough CTAs to stream the weight), more rows dequantize to bf16 for cuBLAS,
~1.35x faster than Marlin at prefill sizes. Wide weights keep Marlin's layout,
whose decode kernel is close to the bandwidth limit there, and dequantize from it
for prefill.
"""

import functools
import os

import torch

from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
    Mxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_mxfp8_marlin_linear,
    prepare_mxfp8_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform
from vllm.sm80 import mxfp8_gemv, split_k
from vllm.sm80.split_k import store_split_k
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_MAX_WEIGHT_ELEMENTS = 4608 * 3072
_MAX_SPLIT_K_ROWS = 32
_BLOCK_N = 32


@triton.jit
def _e4m3_to_f32(w):
    """fp32 values times 2^-8 of e4m3 bytes `w`: the low 7 bits of a byte placed
    at bit 7 of an fp16 are its magnitude times 2^-8, subnormals included."""
    w = w.to(tl.int16)
    return (
        (((w & 0x7F) << 7) | ((w & 0x80) << 8))
        .to(tl.float16, bitcast=True)
        .to(tl.float32)
    )


@triton.jit
def _e8m0_times_2pow8(s):
    return ((s.to(tl.int32) + 8) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _decode_e4m3(w, s, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """bf16 values of e4m3 bytes `w` [BLOCK_N, BLOCK_K] with e8m0 scales `s`."""
    w = tl.reshape(_e4m3_to_f32(w), (BLOCK_N, BLOCK_K // 32, 32))
    w = w * _e8m0_times_2pow8(s)[:, :, None]
    return tl.reshape(w, (BLOCK_N, BLOCK_K)).to(tl.bfloat16)


@triton.jit
def _split_k_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    partial_ptr,
    count_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
    K_ITERS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, BLOCK_M)
    row_mask = rm[:, None] < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for i in range(K_ITERS):
        k0 = (pid_k * K_ITERS + i) * BLOCK_K
        rk = k0 + tl.arange(0, BLOCK_K)
        rg = k0 // 32 + tl.arange(0, BLOCK_K // 32)
        x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=row_mask, other=0.0)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :])
        s = tl.load(s_ptr + rn[:, None] * (K // 32) + rg[None, :])
        acc += tl.dot(x, tl.trans(_decode_e4m3(w, s, BLOCK_N, BLOCK_K)))
    offs = rm[:, None] * N + rn[None, :]
    store_split_k(
        acc, y_ptr, offs, partial_ptr, offs, count_ptr, BLOCK_M * N, row_mask, SPLIT
    )


@triton.jit
def _dequant_kernel(
    w_ptr, s_ptr, out_ptr, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    rg = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    w = tl.load(w_ptr + rn[:, None] * K + rk[None, :])
    s = tl.load(s_ptr + rn[:, None] * (K // 32) + rg[None, :])
    w = _decode_e4m3(w, s, BLOCK_N, BLOCK_K)
    tl.store(out_ptr + rn[:, None] * K + rk[None, :], w)


def _split_k_config(n: int, k: int) -> tuple[int, int, int]:
    """(BLOCK_N, BLOCK_K, SPLIT), tuned at decode batch sizes on the CMP 170HX."""
    block_n = 64 if n > 1024 and n % 64 == 0 else _BLOCK_N
    for split in (12, 8, 4, 2, 1):
        if k % (128 * split) == 0 and (n // block_n) * split <= 512:
            return block_n, 128, split
    return block_n, 128, 1


def _mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
    cuda_rows: int,
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    if m <= cuda_rows:
        return mxfp8_gemv.mxfp8_gemv(x, weight, scale, counts)
    if m > _MAX_SPLIT_K_ROWS:
        w = torch.empty(n, k, dtype=torch.bfloat16, device=x.device)
        _dequant_kernel[(n // _BLOCK_N, k // 128)](
            weight, scale, w, k, BLOCK_N=_BLOCK_N, BLOCK_K=128
        )
        return x @ w.T
    block_m = split_k.block_m(m)
    block_n, block_k, split = _split_k_config(n, k)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    _split_k_kernel[(n // block_n, split)](
        x,
        weight,
        scale,
        y,
        split_k.partials(split, block_m, n, x.device),
        counts,
        m,
        n,
        k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT=split,
        K_ITERS=k // (block_k * split),
        num_warps=4,
        num_stages=3,
    )
    return y


def _mxfp8_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
    cuda_rows: int,
) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])


direct_register_custom_op(
    op_name="sm80_mxfp8_linear",
    op_func=_mxfp8_linear,
    fake_impl=_mxfp8_linear_fake,
)


def relu2_up_proj(
    layer: torch.nn.Module, x: torch.Tensor, clamp_scale: float
) -> torch.Tensor | None:
    """`layer(x)` followed by the clamped squared ReLU in one CUDA GEMV, when
    `layer` runs on it at this batch size; else None."""
    rows = getattr(layer, "mxfp8_cuda_rows", 0)
    if type(x) is not torch.Tensor or x.dim() != 2 or not 0 < x.shape[0] <= rows:
        return None
    return mxfp8_gemv.mxfp8_gemv(
        x, layer.weight, layer.weight_scale, layer.split_k_counts, clamp_scale
    )


class TritonMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A16 for narrow weights on sm80, in the checkpoint layout."""

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp8Static and activation_key in (None, kMxfp8Dynamic)

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if os.environ.get("VLLM_SM80_TRITON_MXFP8", "1") != "1":
            return False, "disabled by VLLM_SM80_TRITON_MXFP8"
        if not current_platform.is_device_capability(80):
            return False, "tuned for sm80 only"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        n, k = c.weight_shape
        if n * k > _MAX_WEIGHT_ELEMENTS:
            return False, "wide weights run faster on Marlin"
        if n % _BLOCK_N or k % 128:
            return False, f"needs N % {_BLOCK_N} == 0 and K % 128 == 0"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight.data = layer.weight.data.view(torch.uint8).contiguous()
        layer.weight_scale.data = layer.weight_scale.data.view(torch.uint8)
        layer.weight_scale.data = layer.weight_scale.data.contiguous()
        n, k = layer.weight.shape
        layer.split_k_counts = torch.zeros(
            n // _BLOCK_N, dtype=torch.int32, device=layer.weight.device
        )
        # Up to 8 rows the CUDA kernel wins (`mxfp8_gemv.py`); it needs whole
        # 64-row tiles, 128-value blocks and scales its bf16 encoding holds.
        layer.mxfp8_cuda_rows = (
            8
            if mxfp8_gemv.available()
            and n % mxfp8_gemv.ROWS_PER_CTA == 0
            and k % 128 == 0
            and int(layer.weight_scale.max()) <= mxfp8_gemv.MAX_SCALE_EXPONENT
            else 0
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.ops.vllm.sm80_mxfp8_linear(
            x.reshape(-1, x.shape[-1]),
            layer.weight,
            layer.weight_scale,
            layer.split_k_counts,
            layer.mxfp8_cuda_rows,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], -1)


_MARLIN_DEQUANT_MIN_ROWS = 1024
_TILE = 1024  # bytes of one 16 (k) x 64 (n) Marlin weight tile


@triton.jit
def _dequant_marlin_kernel(w_ptr, s_ptr, byte_of_ptr, scale_col_ptr, out_ptr, N, K):
    """bf16 [N, K] from Marlin's layout, one coalesced [64 n, 128 k] block per
    program. Tile `kt * N / 64 + nt` holds k in [16 kt, 16 kt + 16) and n in
    [64 nt, 64 nt + 64), its bytes permuted (`byte_of_ptr`: k % 16 * 64 + n % 64
    -> byte); scales are [K / 32, N], each 64 columns permuted (`scale_col_ptr`)."""
    nt = tl.program_id(0)
    n_in = tl.arange(0, 64)[:, None]
    k = tl.program_id(1) * 128 + tl.arange(0, 128)[None, :]
    tile = (k // 16) * (N // 64) + nt
    byte = tl.load(byte_of_ptr + (k % 16) * 64 + n_in)
    w = _e4m3_to_f32(tl.load(w_ptr + tile * 1024 + byte))
    s = tl.load(s_ptr + (k // 32) * N + nt * 64 + tl.load(scale_col_ptr + n_in))
    w = w * _e8m0_times_2pow8(s)
    tl.store(out_ptr + (nt * 64 + n_in) * K + k, w.to(tl.bfloat16))


def _marlin_prefill_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    byte_of: torch.Tensor,
    scale_cols: torch.Tensor,
    n: int,
) -> torch.Tensor:
    k = x.shape[1]
    if x.shape[0] < _MARLIN_DEQUANT_MIN_ROWS:
        return apply_mxfp8_marlin_linear(x, weight, scale, None, n, k)
    w = torch.empty(n, k, dtype=torch.bfloat16, device=x.device)
    _dequant_marlin_kernel[(n // 64, k // 128)](
        weight.view(torch.uint8), scale.view(torch.uint8), byte_of, scale_cols, w, n, k
    )
    return x @ w.T


def _marlin_prefill_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    byte_of: torch.Tensor,
    scale_cols: torch.Tensor,
    n: int,
) -> torch.Tensor:
    return x.new_empty(x.shape[0], n)


direct_register_custom_op(
    op_name="sm80_marlin_prefill_linear",
    op_func=_marlin_prefill_linear,
    fake_impl=_marlin_prefill_linear_fake,
)


@functools.cache
def _marlin_layout(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The byte of each (k % 16, n % 64) in a Marlin tile and the scale column
    of each n % 64, read off
    the repack of a 128 x 64 weight (too small a one gets padded) whose bytes and
    scales encode their place."""
    n = torch.arange(128, device=device)[:, None].expand(128, 64)
    k = torch.arange(64, device=device)[None, :].expand(128, 64)
    probes = []
    for byte, scale in ((n, n[:, :2] % 64), (k, 0 * k[:, :2])):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            byte.to(torch.uint8).view(torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            scale.to(torch.uint8), requires_grad=False
        )
        layer.output_size_per_partition, layer.input_size_per_partition = 128, 64
        prepare_mxfp8_layer_for_marlin(layer)
        probes.append(
            (layer.weight.view(torch.uint8).flatten(), layer.weight_scale.flatten())
        )
    (n_of, scale_n), (k_of, _) = probes
    place = (k_of.long() % 16 * 64 + n_of.long() % 64)[:_TILE]
    scale_n = scale_n.view(torch.uint8)[:64].long()
    assert sorted(place.tolist()) == list(range(_TILE)), "unexpected layout"
    assert sorted(scale_n.tolist()) == list(range(64)), "unexpected scale layout"
    byte_of = torch.argsort(place).to(torch.int32)
    return byte_of, torch.argsort(scale_n).to(torch.int32)


class MarlinPrefillMxfp8LinearKernel(MarlinMxfp8LinearKernel):
    """Marlin, except that prefill-sized batches dequantize its layout to bf16
    for cuBLAS (1.25-1.5x faster at 4k rows)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_device_capability(80):
            return False, "tuned for sm80 only"
        return super().is_supported(compute_capability)

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        n, k = c.weight_shape
        if n % 64 or k % 32:
            return False, "needs whole Marlin tiles (N % 64 == 0, K % 32 == 0)"
        return super().can_implement(c)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        self.byte_of, self.scale_cols = _marlin_layout(layer.weight.device)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.ops.vllm.sm80_marlin_prefill_linear(
            x.reshape(-1, x.shape[-1]),
            layer.weight,
            layer.weight_scale,
            self.byte_of,
            self.scale_cols,
            layer.output_size_per_partition,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], -1)
