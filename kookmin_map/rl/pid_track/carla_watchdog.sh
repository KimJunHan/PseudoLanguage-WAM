#!/usr/bin/env bash
# 호스트 CARLA 감시: 포트별 서버가 죽으면(load_world 세그폴트 등) 다시 띄운다.
#   사용: nohup bash rl/pid_track/carla_watchdog.sh 2200:1 2300:0 2400:0 > logs/carla_watchdog.log 2>&1 &
#   인자 = 포트:GPU어댑터. 학습 환경(residual_env)은 끊기면 재접속을 기다린다.
CARLA=${CARLA:-$HOME/carla_0915/CarlaUE4.sh}
LOGDIR=${LOGDIR:-$HOME/sv/logs}
# 호스트 드라이버 자동 업데이트로 커널 모듈(580.178)과 유저 라이브러리(580.196)가 어긋나면 새 CARLA 가 바로 죽는다(재부팅 전까지).
#   sv 컨테이너에 남은 580.178 라이브러리를 ~/nv178 로 복사해 두었으면 그것을 쓴다.
if [ -f "$HOME/nv178/nvidia_icd.json" ] && ! grep -q "$(cat /proc/driver/nvidia/version | grep -o '580\.[0-9.]*' | head -1)" <(ls /usr/lib/x86_64-linux-gnu/libnvidia-glcore.so.*); then
  ICD=$HOME/nv178/nvidia_icd.json; export LD_LIBRARY_PATH=$HOME/nv178${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
else
  ICD=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
echo "ICD=$ICD"
while true; do
  for pa in "$@"; do
    port=${pa%%:*}; gpu=${pa##*:}
    if ! ss -ltn | grep -q ":${port} "; then
      # 포트가 안 열려 있으면 해당 포트의 남은 프로세스 확인 후 기동(기동 중 60 s 유예)
      if ! pgrep -f "CarlaUE4-Linux-Shipping.*rpc-port=${port}( |$)" > /dev/null; then
        echo "$(date '+%F %T') restart CARLA port ${port} adapter ${gpu}"
        VK_ICD_FILENAMES=$ICD nohup "$CARLA" -RenderOffScreen -nosound \
          -carla-rpc-port=${port} -graphicsadapter=${gpu} > "${LOGDIR}/carla${port}_host.log" 2>&1 &
        sleep 60
      fi
    fi
  done
  sleep 20
done
