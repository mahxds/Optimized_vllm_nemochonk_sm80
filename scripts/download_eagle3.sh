#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="${1:-./eagle3}"
mkdir -p "${OUT_DIR}"
FILE="${OUT_DIR}/eagle3_v10_crown.safetensors"
URL="https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap/resolve/main/eagle3_v10_crown.safetensors"
EXPECTED_SHA256="760af9a92dc1ac49bbf34ac25b2d731f22c55d23125049b877b6d2e655bd19d3"

curl -fL -o "${FILE}" "${URL}"
echo "${EXPECTED_SHA256}  ${FILE}" | sha256sum -c -
echo "Downloaded and verified: ${FILE}"
