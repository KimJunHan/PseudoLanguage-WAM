#!/bin/bash
# 수정(2026-11-19): 새 파일 — 소나타 Orin 에서 한 번에: 번들 내려받기(HF 비공개) → 체크섬 → 도커 이미지 빌드. 실행 뒤 orin/run_container.sh 로 구동.
#   사용: HF_TOKEN=hf_xxx bash bootstrap_orin.sh [--flash]      (--flash: flash-attn 소스 빌드 포함, 수 시간)
#   선행: JetPack 6.x(L4T r36.4) 설치, docker + nvidia-container-runtime(기본 런타임), 디스크 40 GB 이상, 인터넷(apt·pip·HF).
set -euo pipefail
REPO_ID=${LAQ_HF_REPO:-SelfDriving-VLA/laq-ad-orin}
DEST=${LAQ_ORIN_DIR:-$HOME/laq-ad-orin}
: "${HF_TOKEN:?HF_TOKEN(읽기 권한 토큰)을 export 하고 실행}"
command -v docker >/dev/null || { echo "docker 가 없다"; exit 1; }
docker info 2>/dev/null | grep -qi nvidia || echo "경고: docker 에 nvidia 런타임이 보이지 않는다(sudo apt install nvidia-container-toolkit; /etc/docker/daemon.json default-runtime nvidia)"
python3 -m pip install -q --user "huggingface_hub==0.36.2"
export REPO_ID DEST
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id=os.environ["REPO_ID"], repo_type="model", local_dir=os.environ["DEST"], token=os.environ["HF_TOKEN"])
print("downloaded to", p)
PY
cd "$DEST"
sha256sum -c SHA256SUMS --quiet && echo "체크섬 OK"
bash orin/build_image.sh "$@"
echo "다음: cd $DEST && bash orin/run_container.sh shell   (또는 student)"
