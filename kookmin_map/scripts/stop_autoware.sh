#!/bin/bash
# run_autoware.sh 로 띄운 Autoware + HiP-AD 노드 종료.
# Autoware launch 는 SIGINT 후에도 자식(component_container, rviz2 등)이 남는 경우가 있어,
# sv 컨테이너 전용 스크립트로서 PID 1(sleep infinity)·자기 자신을 제외한 모든 프로세스를 정리한다.
cd /workspace/sv
# 보행자 스크립트는 SIGTERM 으로 먼저 끝내 CARLA 에 만든 actor 를 정리하게 한다
pkill -TERM -f "spawn_walkers.py|scenarios.py" 2>/dev/null
for i in $(seq 10); do pgrep -f "spawn_walkers.py|scenarios.py" >/dev/null || break; sleep 1; done
rm -f /tmp/sv_freecam; rm -f logs/hipad_node.pid logs/autoware.pid logs/walkers.pid logs/scenarios.pid
pkill -INT -f "ros2 launch" 2>/dev/null
sleep 5
self=$$
# B2D 평가(eval/b2d_eval.sh: leaderboard_evaluator + 자체 CARLA /opt/carla, tl_monitor 등)는 살려 둔다
keep=$(pgrep -f "b2d_eval|leaderboard_evaluator|/opt/carla/|carla_shim|setpriv|rl/train_compar[e]" ; for k in $(pgrep -f "/opt/carla/|leaderboard_evaluator"); do pgrep -P $k; done)
for p in $(ps -eo pid=); do
    [ "$p" -eq 1 ] || [ "$p" -eq "$self" ] || [ "$p" -eq "$PPID" ] && continue
    echo " $keep " | tr '\n' ' ' | grep -q " $p " && continue
    kill -9 "$p" 2>/dev/null
done
sleep 1
echo "stopped (remaining: $(ps -eo pid= | wc -l) procs; B2D 평가 프로세스는 유지)"
