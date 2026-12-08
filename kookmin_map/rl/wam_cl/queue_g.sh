#!/usr/bin/env bash
# 학생 주기 낮추기 + CUDA Graph 6 경로 평가 줄(safel 설정 = 안전 병합 + 출발 보조, 전처리 경량화·기록 끔). (sv 컨테이너) bash rl/wam_cl/queue_g.sh 2 4 10
cd /workspace/sv
for H in "$@"; do
  N=cascade_safel_g${H}_ctrl6
  [ -f rl/wam_cl/runs/$N/done ] && continue
  WAM_STUDENT_HZ=$H WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 WAM_LITE_PRE=1 WAM_LITE_IO=1 \
    bash rl/wam_cl/run_cl.sh $N /workspace/sv/rl/wam_cl/routes_ctrl6.xml /workspace/sv/rl/wam_cl/wam_cascade_agent.py > /tmp/$N.out 2>&1
  touch rl/wam_cl/runs/$N/done
done
