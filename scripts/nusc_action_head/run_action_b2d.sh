#!/bin/bash
# 신규(2026-12-02): 행동 토큰 주행 머리 v2 B2D — (기록·prep·단위 시험 끝 대기) → select(train 교차 적합) → final → judge_b2d(val 1 회).
#   사전 등록 docs/b2d_action_head_20261202.md (v2 설계 docs/action_head_v2_20261202.md). 실행은 사본으로(results/b2d_action_head_20261202/run_action.<시각>.sh).
#   GPU2(B2D 전용). STOP 파일이면 새 단계를 시작하지 않음. 실패 = 멈춤(재시도 없음). judge.json 이 있으면 judge 거부.
#   시드 = 머리 초기화 시드 0/1/2(학생 GRPO full_s0 하나) — act_s1/s2 는 act_s0 링크(문서 §1).
set -u; set -o pipefail
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
cd $R
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd $R
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
W=results/b2d_action_head_20261202; LOG=$W/run_action.log; STOP=$W/STOP; GPU=2
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log() { echo "[$(date '+%F %T')] [B2D 행동 v2] $*" | tee -a "$LOG"; }
if [ "${RUN_COPY:-0}" != 1 ]; then
    cp_=$W/run_action.$(date +%m%d_%H%M%S).sh; cp "$(readlink -f "$0")" "$cp_"; RUN_COPY=1 exec bash "$cp_" "$@"
fi
exec 8>"$W/.run_action.lock"; flock -n 8 || { echo "이미 실행 중"; exit 1; }
sha256sum -c $W/prereg.sha256 >/dev/null || { log "사전 등록 문서 해시 불일치 → 중지"; exit 2; }
cmp -s $W/prereg_copy.md docs/b2d_action_head_20261202.md || { log "사전 등록 사본 불일치 → 중지"; exit 2; }
# 1) 기록·prep·단위 시험(scripts/nusc_action_head/run_dump_b2d.sh 사본) 끝 대기
until grep -q "DUMP_PREP_DONE" $W/run_dump.log 2>/dev/null; do
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    if grep -q "→ 중지" $W/run_dump.log 2>/dev/null; then log "기록 체인이 멈춤(run_dump.log) → 중지"; exit 4; fi
    sleep 300
done
for sp in train val; do
    [ -f $W/act_s0_$sp.npz ] || { log "act_s0_$sp 없음 → 중지"; exit 4; }
    for s in 1 2; do [ -e $W/act_s${s}_$sp.npz ] || ln -s act_s0_$sp.npz $W/act_s${s}_$sp.npz; done
done
log "기록·prep·단위 시험 완료 확인 — select 시작 준비"
gpu_ok() { local f c; f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1); c=$(nvidia-smi -i $GPU | grep -c CarlaUE4); [ "$f" -ge $(( 18 * 1024 )) ] && [ "$c" = 0 ]; }
for cmd in select final; do
    until gpu_ok; do [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }; log "GPU$GPU 여유 부족(필요 18 GB) 또는 CarlaUE4 → 5 분 뒤"; sleep 300; done
    [ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
    log "$cmd 시작(시드 3 개 동시, 군 G/S/O 차례, GPU$GPU)"
    PIDS=()
    for s in 0 1 2; do
        ( for arm in G S O; do
              [ -f "$STOP" ] && exit 3
              [ $cmd = select ] && [ -f $W/choice_s${s}_$arm.json ] && continue
              [ $cmd = final ] && [ -f $W/final_s${s}_$arm.npz ] && continue
              ACTION_DS=b2d ACTION_W=$W ACTION_ALLOW_GPU=$GPU CUDA_VISIBLE_DEVICES=$GPU \
                  $PY tools/nusc_action_head/head_v2_b2d.py $cmd $s $arm >> $W/head_${cmd}_s$s.log 2>&1 || exit 1
              log "$(grep "^\[$cmd s$s $arm\]" $W/head_${cmd}_s$s.log | tail -1)"
          done ) & PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait $p || rc=1; done
    [ $rc = 0 ] || { log "$cmd 실패 또는 STOP(로그 $W/head_${cmd}_s*.log) → 중지"; exit 6; }
done
[ -f "$STOP" ] && { log "STOP → 중지"; exit 3; }
[ -f $W/judge.json ] && { log "judge.json 이미 있음 → judge 거부"; exit 7; }
sha256sum -c $W/prereg.sha256 >/dev/null || { log "사전 등록 문서 해시 불일치 → judge 중지"; exit 2; }
log "judge_b2d(val 1 회, CPU)"
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_action_head/judge_b2d.py --workers 16 > $W/judge.log 2>&1 || { log "judge 실패(로그 $W/judge.log) → 중지"; exit 8; }
log "$(tail -1 $W/judge.log)"
log "ACTION_B2D_DONE"
