#!/bin/bash
# 수정(2026-11-10): 사용자 결정 "그대로 진행하자" — 정합 경로 속도 수정(docs/match_speed_20261110.diff, 검토 2회 승인·비트 동일) 적용.
#   GPU0 z 속도 0 고정 학습이 다음 체크포인트(iter_22582 + ema_iter_22582)를 다 쓴 직후 PGID 로 멈추고, 원본 5 파일 백업 →
#   검토된 파일(docs/match_speed_20261110_files/) 복사 → 같은 체크포인트에서 재개. 각 단계 실패 시 적용하지 않고 원래 코드로 재개.
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; RN=hipad_navsim_laq_v2_teacher_stage1_e3_nuim_gtfilt_vz0_b32_1gpu; W=$R/results/$RN; K=22582
L=$R/results/match_speed_apply_20261110.log; cd $R
FILES="models/common/sync_free.py models/head/detection_tracking/target.py models/head/online_map/target.py models/head/online_map/match_cost.py models/decoder/unified_decoder.py"
log(){ echo "$(date '+%F %T') $*" >> $L; }
P=$(cat $W/train.pgid); log "대기 시작: PGID $P, iter_$K 기다림"
stable(){ local a b; a=$(stat -c %s "$1" 2>/dev/null) || return 1; sleep 60; b=$(stat -c %s "$1" 2>/dev/null) || return 1; [ "$a" = "$b" ] && [ "$a" -gt 0 ]; }
until [ -f $W/iter_$K.pth ] && [ -f $W/ema_iter_$K.pth ] && stable $W/iter_$K.pth && stable $W/ema_iter_$K.pth; do
  kill -0 $P 2>/dev/null || { log "학습이 먼저 끝남 — 중단"; exit 1; }; sleep 30; done
grep -q "Iter \[$((K+50))/" $(ls -t $W/2*.log | head -1) || { until grep -q "Iter \[$((K+50))/" $(ls -t $W/2*.log | head -1); do sleep 20; done; }
log "체크포인트 확인($(stat -c %s $W/iter_$K.pth) B) — PGID $P 종료"
kill -TERM -$P; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 5; done
kill -0 $P 2>/dev/null && { log "TERM 뒤에도 살아 있음 — 중단(수동 확인)"; exit 1; }
sleep 20; nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -qw $P && { log "GPU 에 PID 남음 — 중단"; exit 1; }
mkdir -p backup; tar czf backup/match_speed_pre_20261110.tgz $FILES && log "원본 백업 backup/match_speed_pre_20261110.tgz"
ok=1; for f in $FILES; do cp docs/match_speed_20261110_files/$f $f || ok=0; done
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; cd $R
PYTHONPATH=. python -c "import models.common.sync_free, models.head.detection_tracking.target, models.head.online_map.target, models.head.online_map.match_cost" >> $L 2>&1 || ok=0
if [ $ok = 1 ]; then touch results/.match_speed_applied; log "수정 적용 완료"; else tar xzf backup/match_speed_pre_20261110.tgz; log "적용 실패 — 원본 복원"; fi
mv $W/stdout.log $W/stdout_pre_resume_$K.log
RESUME=$W/iter_$K.pth setsid nohup bash $R/scripts/navsim/run_s1_vz0_b32_1gpu_g0_20261109.sh > /dev/null 2>&1 < /dev/null &
sleep 10; log "재개 실행: PGID $(cat $W/train.pgid) (iter_$K 에서)"
