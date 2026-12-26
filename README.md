# vLLM NemoChonk-Nano (Mistral 5 Nano 95B-A7B) — A100 SM80 + Fused EAGLE-3 3-Tap Recipe

yeah all text after this is ai generated,to lazy at the moment since it's holidays. But enjoy.
I get speed around 180-280 single stream when generating the voxel world benchmark and 600-800tk/s with 6 streams parallel. I guess it would be faster for people with x16 mod and both cards on one CPU socket and pcigen4.  I've only got x4 PCI gen 3 and they are split on 2 cpu sockets .  now enjoy ai talking.

High-throughput, 100% lossless speculative decoding recipe for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** on **2x NVIDIA A100 80 GB (SM80, PCIe, `PP=2`)**, built on top of official vLLM nightly.

## Key Optimizations Included

1. **SM80 (Ampere) Performance Stack:**
   - Routed MoE side-stream overlap (`routed_moe_overlap.py`)
   - SM80 MXFP8 target `lm_head` (`cuda_rows=24`) & linear kernels (`vllm/sm80/`)
   - Flash Linear Attention `BV=16` tuning (`chunk_delta_h.py`) & streaming parser fix
2. **Fused EAGLE-3 3-Tap MTP (`eagle3_v10_crown.safetensors`, `209 MB`):**
   - Drop-in overlay for `mtp_layers.0` (25/25 tensors) + 3-tap residual fusion (`taps={2, 20, 39}`, `0.0000` trunk KL)
   - Fused Triton 3-tap unit-RMSNorm + concat kernel
   - `int4_asym_g64` Marlin quantized `mtp_fc_3tap` (`14.6 MiB` vs `56.6 MiB` BF16, `~2x` faster, `cos=0.99924`)
   - Single-P2P `PP=2` transfer (packs `tap0` into `hidden_states`, eliminating extra NCCL P2P round-trip)
3. **Probabilistic Speculative Decoding (`N=3`, `T=0.7-0.8`):**
   - `int4_asym_g64` Marlin draft `lm_head` (`0.40 GiB`, full 262k vocabulary)
   - `bfloat16` `draft_logits` cache (fixes dtype mismatch & halves bandwidth)
   - Probabilistic GPU Prompt-N-Gram (`min_n=4, max_n=5`) with exact point-mass override for `RejectionSampler`
   - `draft_min_p` pre-temperature filtering + `draft_temperature_scale=0.9`

## Measured Performance (2x A100 80 GB PCIe-x4, `PP=2`, `210 W` Power Limit)

CAREFULL ALL REAL WORLD SPEEDS ARE HIGHER THE THESE RESULTS

All benchmarks measured at realistic daily-use sampling (`T=0.7` and `T=0.8 + min_p=0.005`, `reasoning_effort=low`, `800` tokens `C=1`, `2400` tokens `C=4`, `~37.2 / 35.5 GiB` VRAM):

| Workload | Throughput |
|---|---:|
| German Technical Prose (`T=0.7`) | `146.4 tok/s` |
| German Technical Prose (`T=0.8, min_p=0.005`) | `144.7 tok/s` |
| FreeText (`T=0.7`) | `142.4 tok/s` |
| Code Editing (`C=1, T=0.8, min_p=0.005`) | `208.0 tok/s` |
| FreeText (`C=4, T=0.8, min_p=0.005`) | `335.0 tok/s` (`83.8 / stream`) |
| Code Editing (`C=4, T=0.8, min_p=0.005`) | `429.1 tok/s` (`107.3 / stream`) |

## Quickstart

```bash
# 1. Download the 209 MB EAGLE-3 3-Tap MTP weight patch (SHA-256 verified)
./scripts/download_eagle3.sh ./eagle3

# 2. Build the patched vLLM Docker image
docker build -t vllm_nemochonk_public:latest .

# 3. Launch (point MODEL_DIR to your local NemoChonk-Nano-95B-A7B checkpoint)
MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview GPUS=0,1 ./start.sh
```

## Disclaimer & Use at Your Own Risk

This repository contains **experimental** CUDA, Triton, and Python patches for vLLM. It is provided **"AS IS"**, without warranty of any kind, express or implied.

- **Use at your own risk:** No liability is assumed for crashes, silent output corruption, hardware wear, or any other damages arising from using these patches or scripts.
- **No model weights included:** This repository does **not** distribute any model weights. The target model and EAGLE-3 3-Tap weights are downloaded separately from Hugging Face and are subject to their own licenses.

## Credits & Licenses

- **Patches & scripts in this repository:** Licensed under **Apache-2.0** (see `LICENSE`). Files under `patches/vllm/` are **modified versions** of upstream [vLLM](https://github.com/vllm-project/vllm) source files (Apache-2.0; original copyright headers preserved).
- **Target model (not included):** [Mistral AI — NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) — subject to the **Mistral 5 Ecosystem Open-Weight License** (Attribution: `2026 - Mistral`).
- **EAGLE-3 3-Tap MTP weights & 3-tap design (not included):** [andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap) (Mistral 5 Ecosystem Open-Weight License) and [andginja/spark.cu](https://github.com/andginja/spark.cu) (MIT).
