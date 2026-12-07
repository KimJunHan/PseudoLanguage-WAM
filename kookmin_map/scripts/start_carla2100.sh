#!/bin/bash
# sv 컨테이너 안에서 CARLA 0.9.15 (/opt/carla) 를 포트 2100 으로 띄운다. CARLA 는 root 실행을 거부하므로 uid 1000 으로 내리되,
# PORT=2200 GPU=1 WINDOW=0 → 두 번째 서버(제어 RL 학습용, 렌더 없음).
# 창 모드 Vulkan 이 /dev/dri 를 열 수 있게 video(44)·render(110) 그룹을 준다. WINDOW=0 이면 off-screen (창 모드는 모니터 붙은 GPU0).
mkdir -p /tmp/carlahome && chown 1000:1000 /tmp/carlahome
cd /opt/carla
MODE="-windowed -ResX=${RESX:-1280} -ResY=${RESY:-720}"; [ "${WINDOW:-1}" = 0 ] && MODE="-RenderOffScreen"
DISPLAY=${DISPLAY:-:1} HOME=/tmp/carlahome nohup setpriv --reuid=1000 --regid=1000 --groups 44,110 ./CarlaUE4.sh $MODE -nosound -carla-rpc-port=${PORT:-2100} -graphicsadapter=${GPU:-0} > /workspace/sv/logs/carla${PORT:-2100}.log 2>&1 &
echo "carla pid $!"
