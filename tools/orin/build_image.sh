#!/bin/bash
# 수정(2026-11-19): 새 파일 — Orin 에서 이미지 빌드. 번들 폴더(HF 에서 받은 곳) 안에서 실행: bash orin/build_image.sh [--flash]
#   환경변수: TORCH_INDEX / TORCH_VERSION / TORCHVISION_VERSION / MAX_JOBS / BASE_IMAGE 로 Dockerfile ARG 덮어쓰기.
set -euo pipefail
cd "$(dirname "$0")/.."
FLASH=0; [ "${1:-}" = "--flash" ] && FLASH=1
ARGS=(--build-arg BUILD_FLASH_ATTN=$FLASH)
for v in BASE_IMAGE TORCH_INDEX TORCH_VERSION TORCHVISION_VERSION NUMPY_VERSION MAX_JOBS; do
  [ -n "${!v:-}" ] && ARGS+=(--build-arg "$v=${!v}")
done
sha256sum -c SHA256SUMS --quiet
docker build "${ARGS[@]}" -t laq-ad-orin:latest -f orin/Dockerfile .
echo "이미지 laq-ad-orin:latest 빌드 완료. 실행: bash orin/run_container.sh"
