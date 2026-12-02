#!/bin/bash
# 신규(2026-12-02): 행동 머리 B2D — 배포 학생(GRPO full_s0 EMA) 계획 질의 전수 기록(val·train 동시, GPU2) → prep_b2d.py(CPU) → 단위 시험(train 만).
#   select/final/judge 는 이 스크립트에 없다(v2 설계 문서·B2D 사전 등록 뒤 별도 스크립트).
#   실행은 사본으로(results/b2d_action_head_20261202/run_dump.<시각>.sh). STOP 파일이면 새 단계를 시작하지 않음. 실패 = 멈춤(재시도 없음).
#   val·train 모두 데이터셋 순서 전체를 한 프로세스가 처음부터 끝까지 순서대로 추론한다: B2D 평가는 클립 경계를 넘어 상태가 이어져
#     (12-02 진단: 클립 경계 5123 에서 시작하면 첫 프레임 0.61 m, 한 클립 데우기 뒤에도 0.50 m 차, 클립 끝까지 1e-3 m 대 잔차)
#     샤드로 나누면 배포 평가와 비트 동일하지 않다 → 분할하지 않는다(val 은 results.pkl 과 12,806 프레임 전부 비트 동일 단언).
set -u; set -o pipefail
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd $R
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/b2d_action_head_20261202; LOG=$W/run_dump.log; STOP=$W/STOP; GPU=${GPU:-2}
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
mkdir -p $W
log() { echo "[$(date '+%F %T')] [B2D 행동 기록] $*" | tee -a "$LOG"; }
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$W/run_dump.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 8>"$W/.run_dump.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
[ "$GPU" = 1 ] && { log "GPU1 금지(B2D CARLA)"; exit 2; }
gpu_ok() { local f c; f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i $GPU | grep -c CarlaUE4); [ "$f" -ge $(( 20 * 1024 )) ] && [ "$c" = 0 ]; }
until gpu_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "GPU$GPU 여유 부족(필요 20 GB, 두 기록) 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
log "기록 시작 GPU$GPU (val·train 동시, 각 한 프로세스 순차)"
PIDS=()
for sp in val train; do
    if [ -f $W/dump_$sp/DONE ]; then log "dump_$sp 완료본 있음 → 재사용"; continue; fi
    [ -e $W/dump_$sp ] && { log "dump_$sp 가 미완성으로 남아 있음 → 사람 확인 필요(덮어쓰지 않음)"; exit 4; }
    ( CUDA_VISIBLE_DEVICES=$GPU HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_action_head/dump_b2d.py --split $sp --out $W/dump_$sp > $W/dump_$sp.log 2>&1 ) & PIDS+=($!)
    log "dump_$sp PID $! 로그 $W/dump_$sp.log"
done
rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || { log "기록 실패(로그 $W/dump_*.log) → 중지"; exit 5; }
log "기록 완료: $(tail -1 $W/dump_val.log) / $(tail -1 $W/dump_train.log)"
[ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
log "prep_b2d(CPU)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/prep_b2d.py >> $W/prep.log 2>&1 || { log "prep 실패(로그 $W/prep.log) → 중지"; exit 6; }
log "$(tail -1 $W/prep.log)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/test_b2d_cpu.py >> $W/test_cpu.log 2>&1 || { log "단위 시험 실패(로그 $W/test_cpu.log) → 중지"; exit 7; }
log "단위 시험 통과($(grep -c '^ok' $W/test_cpu.log) 개)"
log "DUMP_PREP_DONE"
