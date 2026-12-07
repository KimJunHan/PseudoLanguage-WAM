#!/bin/bash
# B2D evaluator 가 $CARLA_ROOT/CarlaUE4.sh 를 실행하는데, sv 컨테이너는 root 이고 UE4 는 root 실행을 거부한다.
# → 실제 CARLA(/opt/carla, 호스트 ~/carla_0915, uid 1000 소유)를 uid 1000 으로 실행하는 shim.
export HOME=/tmp/carla_home_$(id -u 1000 2>/dev/null || echo 1000)
mkdir -p "$HOME" && chown 1000:1000 "$HOME"
exec setpriv --reuid=1000 --regid=1000 --clear-groups env HOME="$HOME" /opt/carla/CarlaUE4.sh "$@"
