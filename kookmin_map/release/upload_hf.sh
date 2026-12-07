#!/usr/bin/env bash
# export_release.sh 결과를 Hugging Face 에 올린다.  사전: pip install -U huggingface_hub && huggingface-cli login
#   HF_USER=<계정> bash release/upload_hf.sh [OUT=~/sv_release]
set -euo pipefail
OUT="${1:-$HOME/sv_release}"; : "${HF_USER:?HF_USER 를 지정하세요}"
MODEL="${HF_MODEL_REPO:-$HF_USER/kookmin-residual-rl}"; DATA="${HF_DATA_REPO:-$HF_USER/kookmin-campus-hdmap}"
huggingface-cli repo create "${MODEL#*/}" --type model -y || true
huggingface-cli repo create "${DATA#*/}" --type dataset -y || true
huggingface-cli upload "$MODEL" "$OUT/hf_model" . --repo-type model --commit-message "RL checkpoints 2026-11-30"
huggingface-cli upload "$DATA" "$OUT/hf_dataset" . --repo-type dataset --commit-message "Kookmin HD map + CARLA world 2026-11-30"
