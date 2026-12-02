#!/bin/bash
# 수정(2026-11-19): 새 파일 — Orin 에서 컨테이너 실행(번들 폴더를 /bundle 로 읽기 전용 마운트: 체크포인트·kmeans·MANIFEST).
#   bash orin/run_container.sh                     → 대화형 셸(ROS2 환경 로드됨)
#   bash orin/run_container.sh student            → 학생 노드 launch(teacher 없음, 실차 토픽은 orin/orin_student.yaml 로 맞춘다)
#   bash orin/run_container.sh replay <clip>      → 번들에 녹화 clip 이 있으면(선택) 재생 시험
set -euo pipefail
cd "$(dirname "$0")/.."
B=$(pwd)
COMMON=(--rm -it --runtime nvidia --network host --ipc host --pid host -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e HIPAD_ATTN_IMPL="${HIPAD_ATTN_IMPL:-sdpa}"
        -v "$B":/bundle:ro -v "$B/orin/orin_student.yaml":/workspace/laq-ad/ros2/hipad_ros2_ws/src/hipad_ros2/config/orin_student.yaml:ro)
case "${1:-shell}" in
  shell) docker run "${COMMON[@]}" laq-ad-orin:latest bash ;;
  student) docker run "${COMMON[@]}" laq-ad-orin:latest bash -lc 'ros2 launch hipad_ros2 student_b2d.launch.py repo_root:=/workspace/laq-ad params_file:=/workspace/laq-ad/ros2/hipad_ros2_ws/src/hipad_ros2/config/orin_student.yaml' ;;
  replay) CLIP=${2:?clip 이름}; docker run "${COMMON[@]}" laq-ad-orin:latest bash -lc "ros2 launch hipad_ros2 replay_test.launch.py repo_root:=/workspace/laq-ad backend:=torch clip:=$CLIP data_root:=/bundle/data/bench2drive_clips close_loop_hz:=10" ;;
  *) echo "usage: $0 [shell|student|replay <clip>]"; exit 2 ;;
esac
