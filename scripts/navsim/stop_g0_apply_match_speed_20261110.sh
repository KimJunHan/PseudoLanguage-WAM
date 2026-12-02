#!/bin/bash
# 수정(2026-11-10): 사용자 결정 "그대로 진행하자"(정합 수정) + "권장안대로"(GPU0 학습을 GPU1+3 2장 × 32 로 옮김) — 정합 경로 속도 수정 적용.
#   GPU0 z 속도 0 고정 학습이 다음 체크포인트(iter_22582 + ema_iter_22582)를 다 쓴 직후 PGID 로 멈추고, 원본 5 파일 백업 →
#   검토된 파일(docs/match_speed_20261110_files/) 복사. 재개하지 않는다(GPU1+3 2장 이어 학습은 시험 뒤 따로 띄움).
R=/home1/irteam/data-vol1/src/HiP-AD_refactor; RN=hipad_navsim_laq_v2_teacher_stage1_e3_nuim_gtfilt_vz0_b32_1gpu; W=$R/results/$RN; K=22582
L=$R/results/match_speed_apply_20261110.log; cd $R
FILES="models/common/sync_free.py models/head/detection_tracking/target.py models/head/online_map/target.py models/head/online_map/match_cost.py models/decoder/unified_decoder.py"
log(){ echo "$(date '+%F %T') $*" >> $L; }
P=$(cat $W/train.pgid); log "대기 시작: PGID $P, iter_$K 기다림"
stable(){ local a b; a=$(stat -c %s "$1" 2>/dev/null) || return 1; sleep 60; b=$(stat -c %s "$1" 2>/dev/null) || return 1; [ "$a" = "$b" ] && [ "$a" -gt 0 ]; }
until [ -f $W/iter_$K.pth ] && [ -f $W/ema_iter_$K.pth ] && stable $W/iter_$K.pth && stable $W/ema_iter_$K.pth; do
  kill -0 $P 2>/dev/null || { log "학습이 먼저 끝남 — 중단"; exit 1; }; sleep 30; done
# 수정(2026-11-10): 로그는 50 의 배수 iter 에만 찍힌다 — 'Iter [22632/' 는 나오지 않아 영원히 대기하던 조건을 "K 이후 첫 로그(k > K)" 로 고침
until [ "$(grep -ohE 'Iter \[[0-9]+/' $(ls -t $W/2*.log | head -1) | tr -dc '0-9\n' | sort -n | tail -1)" -gt $K ] 2>/dev/null; do
  kill -0 $P 2>/dev/null || { log "체크포인트 뒤 로그 전에 학습 종료 — 중단"; exit 1; }; sleep 20; done
log "체크포인트 확인($(stat -c %s $W/iter_$K.pth) B) — PGID $P 종료"
kill -TERM -$P; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 5; done
kill -0 $P 2>/dev/null && { log "TERM 뒤에도 살아 있음 — 중단(수동 확인)"; exit 1; }
sleep 20; nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -qw $P && { log "GPU 에 PID 남음 — 중단"; exit 1; }
mkdir -p backup; tar czf backup/match_speed_pre_20261110.tgz $FILES && log "원본 백업 backup/match_speed_pre_20261110.tgz"
ok=1; for f in $FILES; do cp docs/match_speed_20261110_files/$f $f || ok=0; done
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; cd $R
PYTHONPATH=. python -c "import models.common.sync_free, models.head.detection_tracking.target, models.head.online_map.target, models.head.online_map.match_cost" >> $L 2>&1 || ok=0
if [ $ok = 1 ]; then touch results/.match_speed_applied; log "수정 적용 완료"; else tar xzf backup/match_speed_pre_20261110.tgz; log "적용 실패 — 원본 복원"; fi
log "GPU0 학습 멈춤·정합 수정 적용 끝 — 재개하지 않음(GPU1+3 이동 대기)"
