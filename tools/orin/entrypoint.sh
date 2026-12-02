#!/bin/bash
# 수정(2026-11-19): 새 파일 — 컨테이너 진입점: ROS2 + 워크스페이스 환경을 올리고, 마운트된 번들의 MANIFEST.json 에서 현재 체크포인트를 LAQ_CHECKPOINT 로 export.
set -e
source /opt/ros/humble/setup.bash
source /workspace/laq-ad/ros2/hipad_ros2_ws/install/setup.bash
export PYTHONPATH=/workspace/laq-ad${PYTHONPATH:+:$PYTHONPATH}
if [ -z "${LAQ_CHECKPOINT:-}" ] && [ -f /bundle/MANIFEST.json ]; then
  export LAQ_CHECKPOINT=/bundle/$(python3 -c "import json; print(json.load(open('/bundle/MANIFEST.json'))['checkpoint']['path'])")
fi
if [ -d /bundle/data/kmeans ] && [ ! -e /workspace/laq-ad/data/kmeans ]; then
  mkdir -p /workspace/laq-ad/data && ln -s /bundle/data/kmeans /workspace/laq-ad/data/kmeans
fi
exec "$@"
