# SPDX-License-Identifier: Apache-2.0
"""MXFP8 (e4m3 weights, e8m0 scale per 32) x bf16 GEMM for decode batches, CUDA.

Tensor cores (mma.m16n8k16, bf16): weights are the 16-row A operand, up to 32
tokens the 8-wide B operand. The dot product ignores the order of K, so each
thread loads 8 contiguous checkpoint bytes per 32-value group (coalesced, no
repack) and reads the matching 8 activations from shared memory in one 16-byte
load. e4m3 -> bf16 is a byte permute and a shift-and-mask (value * 2^-120), the
group scale 2^(s - 127 + 120) one packed bf16 multiply: no fp32 FMA, which the
CMP 170HX throttles. Split-K partials are summed in split order by the last CTA
of each 64-row tile, whose counter it resets.
"""

import functools

import torch

MAX_ROWS = 32
ROWS_PER_CTA = 64
# Largest e8m0 scale the bf16 scale 2^(s - 7) can hold (s + 120 <= 254).
MAX_SCALE_EXPONENT = 134

_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t w, uint32_t sel) {
  // Bytes to bits [8, 16) and [24, 32): sign lands on bf16's, the 7 magnitude
  // bits move down 4 to the exponent/mantissa fields (value * 2^-120).
  const uint32_t t = __byte_perm(w, 0, sel);
  return ((t >> 4) & 0x07F007F0u) | (t & 0x80008000u);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),
                             *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// With act > 0, relu(act * tanh(y / act))^2 of the bf16 result y.
__device__ __forceinline__ __nv_bfloat16 finish(float v, float act, float inv_act) {
  if (act <= 0.f) return __float2bfloat16(v);
  const float c = act * tanhf(__bfloat162float(__float2bfloat16(v)) * inv_act);
  const float r = c > 0.f || c != c ? c : 0.f;
  return __float2bfloat16(r * r);
}

// acc[n]: rows row0 + g (+8), tokens n * 8 + 2t (+1). Split-K partials are
// summed in split order by the last CTA of each 64-row tile.
template <int NT>
__device__ __forceinline__ void store_tile(const float (&acc)[NT][4], int row0, int g,
                                           int t, __nv_bfloat16* __restrict__ out,
                                           float* partial, uint32_t* counts, int M,
                                           int N, float act, float inv_act) {
  __shared__ bool is_last;
  const int splits = gridDim.y;
  if (splits == 1) {
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = n * 8 + 2 * t + (i & 1), row = row0 + g + (i >> 1) * 8;
        if (tok < M) out[(int64_t)tok * N + row] = finish(acc[n][i], act, inv_act);
      }
    return;
  }
  float* part = partial + (int64_t)blockIdx.y * M * N;
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tok = n * 8 + 2 * t + (i & 1), row = row0 + g + (i >> 1) * 8;
      if (tok < M) part[(int64_t)tok * N + row] = acc[n][i];
    }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) is_last = atomicAdd(counts + blockIdx.x, 1u) == splits - 1;
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  // Splits summed in order; up to 16 loads per output issued together.
  for (int i = threadIdx.x; i < M * 64; i += blockDim.x) {
    const int tok = i / 64, row = blockIdx.x * 64 + i % 64;
    const float* src = partial + (int64_t)tok * N + row;
    float v[16];
#pragma unroll
    for (int sp = 0; sp < 16; ++sp)
      v[sp] = sp < splits ? __ldcg(src + (int64_t)sp * M * N) : 0.f;
    float sum = 0.f;
#pragma unroll
    for (int sp = 0; sp < 16; ++sp) sum += v[sp];
    out[(int64_t)tok * N + row] = finish(sum, act, inv_act);
  }
  if (threadIdx.x == 0) counts[blockIdx.x] = 0;
}

// Grid: (N / 64, split). 4 warps, 16 rows each. NT tiles of 8 tokens. B operands
// come straight from global memory (the activations are tiny and stay in L1);
// each warp prefetches the next batch of weights while it computes the current.
template <int NT>
__global__ void __launch_bounds__(128) mxfp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t ldx, const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s, __nv_bfloat16* __restrict__ out, float* partial,
    uint32_t* counts, int M, int N, int K, int k_chunk, float act, float inv_act) {
  // Per 64-value block a thread loads 16 bytes of each of its two rows: groups
  // 2b (threads 0-1) and 2b + 1 (threads 2-3), scaled before the MMA, so an MMA
  // may mix groups. Step s takes bytes [4s, 4s + 4) of every thread's 16.
  constexpr int P = 2;  // blocks per batch
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 64 + warp * 16;
  const int k0 = blockIdx.y * k_chunk;
  const int64_t num_groups = K / 32;
  const uint8_t* w0 = w + (int64_t)(row0 + g) * K + k0 + 16 * t;
  const uint8_t* w1 = w0 + 8 * (int64_t)K;
  const uint8_t* s0p = s + (int64_t)(row0 + g) * num_groups + k0 / 32 + (t >> 1);
  const uint8_t* s1p = s0p + 8 * num_groups;
  // Token rows past M read row M - 1; their outputs are dropped.
  const __nv_bfloat16* xb[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n)
    xb[n] = x + (int64_t)min(n * 8 + g, M - 1) * ldx + k0 + 16 * t;

  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  uint4 q0[P], q1[P];
  uint32_t sc0[P], sc1[P];
  auto load = [&](int b0) {
#pragma unroll
    for (int p = 0; p < P; ++p) {
      q0[p] = __ldg(reinterpret_cast<const uint4*>(w0 + (b0 + p) * 64));
      q1[p] = __ldg(reinterpret_cast<const uint4*>(w1 + (b0 + p) * 64));
      sc0[p] = __ldg(s0p + 2 * (b0 + p));
      sc1[p] = __ldg(s1p + 2 * (b0 + p));
    }
  };
  const int blocks = k_chunk / 64;
  load(0);
  for (int b0 = 0; b0 < blocks; b0 += P) {
    uint4 c0[P], c1[P];
    uint32_t d0[P], d1[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
      c0[p] = q0[p], c1[p] = q1[p], d0[p] = sc0[p], d1[p] = sc1[p];
    }
    if (b0 + P < blocks) load(b0 + P);
#pragma unroll
    for (int p = 0; p < P; ++p) {
      uint32_t s0 = (d0[p] + 120u) << 7, s1 = (d1[p] + 120u) << 7;
      s0 |= s0 << 16;
      s1 |= s1 << 16;
      const uint32_t r0[4] = {c0[p].x, c0[p].y, c0[p].z, c0[p].w};
      const uint32_t r1[4] = {c1[p].x, c1[p].y, c1[p].z, c1[p].w};
      uint32_t a[4][4];
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        a[st][0] = bf16x2_mul(e4m3x2_to_bf16x2(r0[st], 0x1404), s0);
        a[st][1] = bf16x2_mul(e4m3x2_to_bf16x2(r1[st], 0x1404), s1);
        a[st][2] = bf16x2_mul(e4m3x2_to_bf16x2(r0[st], 0x3424), s0);
        a[st][3] = bf16x2_mul(e4m3x2_to_bf16x2(r1[st], 0x3424), s1);
      }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint4* xv = reinterpret_cast<const uint4*>(xb[n] + (b0 + p) * 64);
        const uint4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
        mma_bf16(acc[n], a[0], x0.x, x0.y);
        mma_bf16(acc[n], a[1], x0.z, x0.w);
        mma_bf16(acc[n], a[2], x1.x, x1.y);
        mma_bf16(acc[n], a[3], x1.z, x1.w);
      }
    }
  }

  store_tile<NT>(acc, row0, g, t, out, partial, counts, M, N, act, inv_act);
}

// bf16 weights: per 32 values a thread loads 16 bytes of each of its two rows
// and the matching 16 bytes of activations, which feed two MMAs. With NORM (one
// split), each CTA first RMS-normalizes the M rows into shared memory as vLLM's
// rms_norm does (bf16(x * rsqrt(mean(x^2) + eps) * norm_w)) and reads them there.
template <int NT, bool NORM>
__global__ void __launch_bounds__(128) bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t ldx,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
    float* partial, uint32_t* counts, int M, int N, int K, int k_chunk, float act,
    float inv_act, const __nv_bfloat16* __restrict__ norm_w, float eps) {
  constexpr int U = 4;  // 32-value steps per batch
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 64 + warp * 16;
  const int k0 = blockIdx.y * k_chunk;
  extern __shared__ uint4 normed[];
  if (NORM) {
    // Warp w normalizes rows w, w + 4, ...
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(normed);
    for (int m = warp; m < M; m += 4) {
      const __nv_bfloat16* xr = x + (int64_t)m * ldx;
      uint4 q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (lane * 8 + i * 256 < K)
          q[i] = *reinterpret_cast<const uint4*>(xr + lane * 8 + i * 256);
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (lane * 8 + i * 256 >= K) break;
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&q[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float f = __bfloat162float(b[j]);
          v += f * f;
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      const float inv = rsqrtf(v / K + eps);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = lane * 8 + i * 256;
        if (k >= K) break;
        const uint4 wq = *reinterpret_cast<const uint4*>(norm_w + k);
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&q[i]);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wq);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          b[j] =
              __float2bfloat16(__bfloat162float(b[j]) * inv * __bfloat162float(wb[j]));
        *reinterpret_cast<uint4*>(xs + m * K + k) = q[i];
      }
    }
    __syncthreads();
    x = xs;
    ldx = K;
  }
  const __nv_bfloat16* w0 = w + (int64_t)(row0 + g) * K + k0 + 8 * t;
  const __nv_bfloat16* w1 = w0 + 8 * (int64_t)K;
  const __nv_bfloat16* xb[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n)
    xb[n] = x + (int64_t)min(n * 8 + g, M - 1) * ldx + k0 + 8 * t;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  uint4 q0[U], q1[U];
  auto load = [&](int s0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      q0[u] = __ldg(reinterpret_cast<const uint4*>(w0 + (s0 + u) * 32));
      q1[u] = __ldg(reinterpret_cast<const uint4*>(w1 + (s0 + u) * 32));
    }
  };
  const int steps = k_chunk / 32;
  load(0);
  for (int s0 = 0; s0 < steps; s0 += U) {
    uint4 c0[U], c1[U];
#pragma unroll
    for (int u = 0; u < U; ++u) c0[u] = q0[u], c1[u] = q1[u];
    if (s0 + U < steps) load(s0 + U);
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint4* xp = reinterpret_cast<const uint4*>(xb[n] + (s0 + u) * 32);
        const uint4 xv = NORM ? *xp : __ldg(xp);
        const uint32_t a0[4] = {c0[u].x, c1[u].x, c0[u].y, c1[u].y};
        const uint32_t a1[4] = {c0[u].z, c1[u].z, c0[u].w, c1[u].w};
        mma_bf16(acc[n], a0, xv.x, xv.y);
        mma_bf16(acc[n], a1, xv.z, xv.w);
      }
  }
  store_tile<NT>(acc, row0, g, t, out, partial, counts, M, N, act, inv_act);
}

}  // namespace

#define DISPATCH_NT(NT_EXPR, LAUNCH) \
  switch (NT_EXPR) {                \
    case 1: LAUNCH(1); break;       \
    case 2: LAUNCH(2); break;       \
    case 3: LAUNCH(3); break;       \
    default: LAUNCH(4); break;      \
  }

void mxfp8_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor out,
                torch::Tensor partial, torch::Tensor counts, int64_t split, double act,
                double inv_act) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  const dim3 grid(N / 64, split);
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH(NT)                                                                   \
  mxfp8_gemv_kernel<NT><<<grid, 128, 0, stream>>>(                                \
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0),             \
      w.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(),                                  \
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), partial.data_ptr<float>(),   \
      reinterpret_cast<uint32_t*>(counts.data_ptr()), M, N, K, K / split, act,      \
      inv_act)
  DISPATCH_NT((M + 7) / 8, LAUNCH)
#undef LAUNCH
}

void bf16_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out,
               torch::Tensor partial, torch::Tensor counts, int64_t split, double act,
               double inv_act, std::optional<torch::Tensor> norm_w, double eps) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  const dim3 grid(N / 64, split);
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool norm = norm_w.has_value();
  const auto* nw = norm ? reinterpret_cast<const __nv_bfloat16*>(norm_w->data_ptr())
                        : nullptr;
  const int smem = norm ? M * K * 2 : 0;
#define LAUNCH(NT)                                                                   \
  (norm ? bf16_gemv_kernel<NT, true> : bf16_gemv_kernel<NT, false>)              \
      <<<grid, 128, smem, stream>>>(                                               \
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0),             \
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),                          \
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), partial.data_ptr<float>(),   \
      reinterpret_cast<uint32_t*>(counts.data_ptr()), M, N, K, K / split, act,      \
      inv_act, nw, eps)
  DISPATCH_NT((M + 7) / 8, LAUNCH)
#undef LAUNCH
}
"""


@functools.cache
def _module():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="sm80_mxfp8_gemv",
        cpp_sources="void mxfp8_gemv(torch::Tensor, torch::Tensor, torch::Tensor, "
        "torch::Tensor, torch::Tensor, torch::Tensor, int64_t, double, double);\n"
        "void bf16_gemv(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
        "torch::Tensor, int64_t, double, double, std::optional<torch::Tensor>, "
        "double);",
        cuda_sources=_SOURCE,
        functions=["mxfp8_gemv", "bf16_gemv"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_80,code=sm_80", "-I/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include"],
    )


@functools.cache
def available() -> bool:
    """Whether the extension builds (needs nvcc: CUDA_HOME, ninja on PATH)."""
    try:
        _module()
    except Exception as e:  # noqa: BLE001
        from vllm.logger import init_logger

        init_logger(__name__).warning("sm80 MXFP8 CUDA GEMM unavailable: %s", e)
        return False
    return True


def split_for(n: int, k: int, m: int) -> int:
    """K splits (at most 16, whole 128-value batches): only as many as it takes
    to reach ~2.6 CTAs per SM (192), since each split costs a partial round trip,
    and none for K <= 1024, where that round trip costs more than it buys."""
    if k <= 1024:
        return 1
    tiles = n // ROWS_PER_CTA
    groups = k // 32
    best = 1
    for split in range(1, 17):
        if groups % (4 * split) == 0:
            best = split
            if tiles * split >= 500:
                break
    return best


def _outputs(x: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    m, k = x.shape
    split = split_for(n, k, m)
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    partial = torch.empty(
        (split if split > 1 else 0) * m * n, dtype=torch.float32, device=x.device
    )
    return out, partial, split


def mxfp8_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
    relu2_clamp: float = 0.0,
) -> torch.Tensor:
    """`x @ weight.T`, then `relu(c * tanh(y / c)) ** 2` if `relu2_clamp` is c > 0."""
    out, partial, split = _outputs(x, weight.shape[0])
    inv = 1.0 / relu2_clamp if relu2_clamp > 0 else 0.0
    _module().mxfp8_gemv(
        x, weight, scale, out, partial, counts, split, relu2_clamp, inv
    )
    return out


def bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    counts: torch.Tensor,
    norm: tuple[torch.Tensor, float] | None = None,
) -> torch.Tensor:
    """`x @ weight.T` for bf16 weights, same constraints as `mxfp8_gemv`; with
    `norm` = (weight, eps), of RMS-normalized `x` (K <= 1024, M * K * 2 bytes of
    shared memory)."""
    out, partial, split = _outputs(x, weight.shape[0])
    norm_w, eps = norm if norm is not None else (None, 0.0)
    assert norm is None or split == 1
    _module().bf16_gemv(x, weight, out, partial, counts, split, 0.0, 0.0, norm_w, eps)
    return out
