#!/usr/bin/env bash
set -euo pipefail

NAME="${NAME:-vllm_nemochonk_public}"
IMAGE="${IMAGE:-vllm_nemochonk_public:latest}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview}"
EAGLE3_DIR="${EAGLE3_DIR:-$(pwd)/eagle3}"
CACHE_DIR="${CACHE_DIR:-$(pwd)/.cache}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8080}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nemochonk-nano}"
NUM_SPEC="${NUM_SPEC:-3}"
TEMP_SCALE="${TEMP_SCALE:-0.9}"
NGRAM_LOOKUP="${NGRAM_LOOKUP:-1}"
NGRAM_MIN="${NGRAM_MIN:-4}"
NGRAM_MAX="${NGRAM_MAX:-5}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.52}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"

if [[ ! -f "${EAGLE3_DIR}/eagle3_v10_crown.safetensors" ]]; then
  echo "ERROR: ${EAGLE3_DIR}/eagle3_v10_crown.safetensors not found."
  echo "Run ./scripts/download_eagle3.sh first."
  exit 1
fi

mkdir -p "${CACHE_DIR}/vllm" "${CACHE_DIR}/triton"
docker rm -f "${NAME}" >/dev/null 2>&1 || true

docker run -d --name "${NAME}" --restart unless-stopped \
  --gpus "\"device=${GPUS}\"" \
  --ipc host \
  --shm-size 16g \
  --ulimit memlock=-1 \
  --ulimit nofile=65536 \
  -p "0.0.0.0:${PORT}:8080" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${EAGLE3_DIR}:/eagle3:ro" \
  -v "${CACHE_DIR}/vllm:/root/.cache" \
  -v "${CACHE_DIR}/triton:/root/.triton" \
  -e VLLM_ML5_EAGLE3_PATCH=/eagle3/eagle3_v10_crown.safetensors \
  -e VLLM_MTP_NGRAM_LOOKUP="${NGRAM_LOOKUP}" \
  -e VLLM_MTP_NGRAM_MIN="${NGRAM_MIN}" \
  -e VLLM_MTP_NGRAM_MAX="${NGRAM_MAX}" \
  "${IMAGE}" /model \
  --host 0.0.0.0 --port 8080 \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  -tp 1 -pp 2 --max-model-len "${MAX_MODEL_LEN}" --max-num-seqs 8 --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" --max-num-batched-tokens 8192 \
  --sparse-indexer-topk-backend auto \
  --compilation-config "{\"prefill_cudagraph_capture_token_sizes\":[1,2,4,8,16,32,64,128,256,384,512,768,1024,1408,2048,2816]}" \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC},\"draft_sample_method\":\"probabilistic\",\"draft_temperature_scale\":${TEMP_SCALE}}" \
  --async-scheduling \
  --reasoning-parser mistral \
  --enable-auto-tool-choice --tool-call-parser mistral

echo "Started ${NAME} on port ${PORT} (GPUs=${GPUS}, PP=2, EAGLE-3 3-Tap N=${NUM_SPEC}, scale=${TEMP_SCALE})"
