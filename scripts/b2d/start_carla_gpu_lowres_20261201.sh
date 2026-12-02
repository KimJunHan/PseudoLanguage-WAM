#!/bin/bash
# 수정(2026-12-01): 새 파일 — /home1/irteam/data-vol1/carla/tools/start_carla_gpu.sh(수정 안 함)의 사본 + 관전 뷰 해상도 축소(-ResX/-ResY).
#   220 단계 하네스 개선(docs/b2d_throughput_diag_20261201.md C(ii)). 센서 카메라는 자기 렌더 타깃을 쓰므로 영상이 같아야 한다 —
#   220 직전 스모크(scripts/b2d/smoke_220fast_20261201.sh)가 정책 카메라 6 대 영상 비교로 확인한다. 인자·출력은 원본과 같다.
# start_carla_gpu_lowres_20261201.sh <graphicsadapter> <rpc_port> <logfile> : prints PGID.
E=/home1/irteam/data-vol1/anaconda3/envs/b2d_carla
export CARLA_ROOT=/home1/irteam/data-vol1/carla/CARLA_0.9.15
export LD_LIBRARY_PATH=$E/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export XDG_RUNTIME_DIR=/home1/irteam/data-vol1/carla/.xdg_runtime; mkdir -p $XDG_RUNTIME_DIR; chmod 700 $XDG_RUNTIME_DIR
ADP=$1; PORT=$2; LOG=$3
RX=${CARLA_RESX:-64}; RY=${CARLA_RESY:-64}   # 수정(2026-12-01)
setsid nohup $CARLA_ROOT/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=$PORT -graphicsadapter=$ADP -ResX=$RX -ResY=$RY > $LOG 2>&1 < /dev/null &   # 수정(2026-12-01): -ResX/-ResY
echo $!
