# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels that stand in for Hopper/Blackwell-only ones on sm_80."""

from vllm.platforms import current_platform


def is_sm80() -> bool:
    """Ampere-class CUDA device (no fp8 tensor cores, no DeepGEMM)."""
    return current_platform.is_cuda() and current_platform.is_device_capability_family(
        80
    )
