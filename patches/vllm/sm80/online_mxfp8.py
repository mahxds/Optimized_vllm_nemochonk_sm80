# SPDX-License-Identifier: Apache-2.0
"""Online BF16 -> OCP MXFP8 (e4m3fn + e8m0/32) quantization at load time for SM80.

Quantizes unquantized BF16 dense linears (e.g. GDP wqkv_gate, o_proj) inside
`process_weights_after_loading` into the exact checkpoint layout consumed by
`vllm.sm80.mxfp8_linear` / `mxfp8_gemv.so` (sm_80 CUDA tensor-core GEMV).
"""

import torch

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.sm80 import mxfp8_gemv
_BLOCK_N = 32


def quantize_bf16_to_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 [N, K] (K % 32 == 0) to (e4m3fn_u8 [N, K], e8m0_u8 [N, K//32])."""
    n, k = weight.shape
    assert k % 32 == 0, f"K must be multiple of 32, got {k}"
    dev = weight.device
    # Process in row chunks to keep peak temporary memory tiny (~few tens of MB).
    chunk = 2048
    q_out = torch.empty((n, k), dtype=torch.uint8, device=dev)
    s_out = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)
    max_exp_u8 = mxfp8_gemv.MAX_SCALE_EXPONENT  # 134 -> exp <= 7
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        w = weight[r0:r1].float().view(r1 - r0, k // 32, 32)
        amax = w.abs().amax(dim=-1).clamp_min(1e-12)
        # Choose power-of-two scale rounding up so values stay within e4m3 max (448).
        exp = torch.ceil(torch.log2(amax / 448.0))
        exp = exp.clamp(min=-127.0, max=float(max_exp_u8 - 127))
        scale_f32 = torch.pow(2.0, exp)
        q = (w / scale_f32.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        q_out[r0:r1] = q.view(torch.uint8).reshape(r1 - r0, k)
        s_out[r0:r1] = (exp + 127.0).to(torch.uint8)
    return q_out.contiguous(), s_out.contiguous()


class OnlineMxfp8LinearMethod(UnquantizedLinearMethod):
    """Loads BF16 weights normally, then quantizes to MXFP8 for sm80_mxfp8_linear."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        assert w.dtype == torch.bfloat16, f"Expected bf16, got {w.dtype}"
        n, k = w.shape
        assert n % 64 == 0 and k % 128 == 0, f"Bad MXFP8 shape {(n, k)}"
        q_u8, s_u8 = quantize_bf16_to_mxfp8(w)
        # Replace parameter storage in-place so BF16 memory is freed immediately.
        layer.weight = torch.nn.Parameter(q_u8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s_u8, requires_grad=False)
        layer.split_k_counts = torch.zeros(
            n // _BLOCK_N, dtype=torch.int32, device=q_u8.device
        )
        cuda_ok = (
            mxfp8_gemv.available()
            and n % mxfp8_gemv.ROWS_PER_CTA == 0
            and k % 128 == 0
            and int(s_u8.max()) <= mxfp8_gemv.MAX_SCALE_EXPONENT
        )
        layer.mxfp8_cuda_rows = 8 if cuda_ok else 0

    def apply(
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
