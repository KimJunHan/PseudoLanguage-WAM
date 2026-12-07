#!/bin/bash
# 컨테이너 시작 시: ROS 2 Humble + Autoware + HiP-AD venv 활성화 → 체크포인트/anchor 준비 → CMD 실행
set -e
source /opt/ros/humble/setup.bash
source /opt/autoware/setup.bash
source ${VENV}/bin/activate

CKPT=${HIPAD_ROOT}/ckpts/hipad_stage2.pth
URL=https://github.com/nullmax-vision/HiP-AD/releases/download/weighs/hipad_stage2.pth

if [ ! -f "$CKPT" ]; then
    echo "[sv] checkpoint 다운로드 (1.1GB) -> $CKPT"
    wget -q --show-progress -O "$CKPT.part" "$URL" && mv "$CKPT.part" "$CKPT"
fi

if [ ! -f "${HIPAD_ROOT}/data/kmeans/b2d_det_900.npy" ]; then
    echo "[sv] anchor npy 복원"
    python /opt/sv/make_anchors.py --ckpt "$CKPT" --out "${HIPAD_ROOT}/data/kmeans"
fi

exec "$@"
