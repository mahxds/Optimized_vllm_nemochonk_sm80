ARG BASE_IMAGE=vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
FROM ${BASE_IMAGE}

# Bake SM80 + Probabilistic GPU N-Gram + Fused EAGLE-3 3-Tap MTP patches cleanly into vLLM
COPY patches/vllm/ /usr/local/lib/python3.14/dist-packages/vllm/
COPY patches/routed_moe_configs/ /routed_moe_configs/

ENV VLLM_MTP_DRAFT_HEAD=int4_asym_g64 \
    VLLM_MARLIN_USE_ATOMIC_ADD=1 \
    VLLM_MTP_NGRAM_LOOKUP=1 \
    VLLM_MTP_NGRAM_MIN=4 \
    VLLM_MTP_NGRAM_MAX=5 \
    VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1 \
    VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR=/routed_moe_configs
