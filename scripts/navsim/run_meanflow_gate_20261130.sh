#!/bin/bash
# 신규(2026-11-30): MeanFlow 계획 후보 생성기 관문 G1(사전 등록 docs/meanflow_planner_20261130.md §4) — 대기기 + 실행기.
#   사용자 요청 11-30 19:3x "mean flow diffusion 개념을 도입해서 성능 개선을 시도하자"(≤ 1 일 관문 승인 범위). navtrain 만, held·navtest·navhard 안 씀.
#   수정(2026-11-30 20:xx): 사용자 요청 19:5x(MeanFuser·ManeuverFlow 참고) — 추가 군 gmn(MeanFuser 자료 적합 Gaussian 혼합 사전, 문서 §8). 군 3 개(ctrl·mf·gmn) × 시드 3.
#   실행은 사본으로: cp 이 파일 results/meanflow_20261130/run.<시각>.sh && setsid nohup bash <사본> > results/meanflow_20261130/runner.out 2>&1 &
#   중지: touch results/meanflow_20261130/STOP (대기 중이면 바로, 실행 중이면 60 초 안에 우리 작업 그룹 종료).
#
#   [GPU 고르기 — 다른 체인이 곧 잡을 GPU 는 피한다]
#     후보 순서 3 → 0. GPU1(B2D CARLA)은 절대 쓰지 않는다. 수정(2026-11-30 20:0x): 사용자 결정 — GPU2 도 후보에서 뺌(nuScenes 본 학습 예약).
#     조건(모두): (a) 그 GPU 의 compute 프로세스 0 개, (b) CarlaUE4 -graphicsadapter=<g> 없음,
#       (c) GPU 0·3: nuScenes DN 최종 체인(results/nusc_dn_final_20261127/.chain.lock, GPUS_OK="3 0")이 실행 중이 아니고 살아 있는 claims/gpu<g>.* 없음,
#           GPU 0: NAVSIM 에이전트 재덤프 실행기(results/navsim_epdms91_20261130/agentdump/run.*.sh)가 실행 중이 아님,
#       (d) GPU 2: 앙상블 지도 증류 관문 실행기(results/nusc_gpu2_direction_20261130/.lock) 가 실행 중이 아님,
#       (e) (a)–(d) 가 10 분 간격 연속 3 회(20 분) 유지(체인의 단계 사이 빈틈을 잡지 않도록), 여유 메모리 ≥ NEED_GB.
#     잡으면 results/meanflow_20261130/claims/gpu<g>.<pid> 를 남긴다(다른 실행기가 볼 수 있게). 10 분마다 다시 확인, 최대 대기 MAX_WAIT_H.
#
#   [단계 — 표식 파일로 이어 하기, 실패는 그 자리에서 멈춤(건너뛰기·무시 없음)]
#     0) CPU 시험(tools/verify_meanflow/*) → GPU 스모크: (i) 꺼짐 검사 — GRPO s0 로 원래 평가 config 와 test_mf_off.py(머리 계산만) 덤프 20 창이
#        modes16·poses16·raw16·resc16·feat16·veto16·sel 비트 동일, (ii) mf·ctrl 학습 12 iter(손실 유한, plan_loss_meanflow 있음, 동결 검사 통과)
#     1) 학습 9 개(ctrl·mf·gmn × 시드 0·1·2, 6,456 iter) 동시 6, 각 data.workers_per_gpu=6
#     2) EMA 변환(tools/ema_to_ckpt.py --config) → 3) 덤프(navtrain 옛 tune 사슬 창 chains_ext[27203, 36205), 9,002 token, 결정적) 9 개, 동시 6
#     4) CPU 채점(score_chain_states.py, navtrain 지표 캐시) → 5) 판정 tools/navsim/meanflow/gate_mf.py → decision.json. 그 뒤는 사용자에게 보고.
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset HIPAD_ALLOW_GPU0 HEADROOM_ALLOW_GPU EPDMS92_ALLOW_GPU2 HIPAD_DAF_DETERMINISTIC
O=results/meanflow_20261130
mkdir -p $O/claims $O/runs $O/dump
exec 9>"$O/.lock"; flock -n 9 || { echo "이미 실행 중($O/.lock)"; exit 1; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
D=configs/navsim/v2_teacher/meanflow_20261130
TCFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
MCFG=$D/test_mf.py
CH=results/navsim_epdms90_20261123/chains_ext.npz
START=27203; COUNT=9002
IT=6456
NEED_GB=${NEED_GB:-110}           # 학습 6 개 동시(각 ≤ 15 GB 예상) + 여유
MAX_WAIT_H=${MAX_WAIT_H:-72}
CANDS="3 0"   # 수정(2026-11-30 20:0x): 사용자 결정 — GPU2 는 nuScenes 본 학습(앙상블 지도 증류) 예약 → 후보에서 뺌 #이전 "2 3 0"
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 15; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
devlost() { grep -rho --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
guard() {
  [ -f $O/STOP ] && { log "STOP 파일 → 중지"; kill_all; echo MF_STOPPED >> $O/run.log; rm -f $O/claims/gpu*.$$; exit 3; }
  if [ "${GPU:-}" = 0 ]; then local n; n=$(devlost)
    [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → GPU0 작업 중지"; kill_all; echo MF_DEVLOST >> $O/run.log; exit 4; }
  fi
  return 0
}
lock_held() { [ -e "$1" ] || return 1; flock -n "$1" true 2>/dev/null && return 1; return 0; }
live_claims() { local f p n=0; for f in $1/claims/gpu$2.*; do [ -f "$f" ] || continue; p=${f##*.}; kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
why_busy() {  # why_busy <g> → 바쁜 이유 출력 후 0, 비었으면 1
  local g=$1 u n
  [ "$g" = 1 ] && { echo "GPU1 은 금지"; return 0; }
  u=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader)
  n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  [ "$n" -gt 0 ] && { echo "compute 프로세스 $n"; return 0; }
  pgrep -f "CarlaUE4.*graphicsadapter=$g" >/dev/null && { echo "CARLA"; return 0; }
  if [ $g = 0 ] || [ $g = 3 ]; then
    lock_held results/nusc_dn_final_20261127/.chain.lock && { echo "nuScenes DN 최종 체인 실행 중(GPUS_OK 3 0)"; return 0; }
    [ "$(live_claims results/nusc_dn_final_20261127 $g)" -gt 0 ] && { echo "DN 체인 claim"; return 0; }
  fi
  if [ $g = 0 ]; then pgrep -f "navsim_epdms91_20261130/agentdump/run" >/dev/null && { echo "NAVSIM 에이전트 재덤프 실행기"; return 0; }; fi
  if [ $g = 2 ]; then lock_held results/nusc_gpu2_direction_20261130/.lock && { echo "앙상블 지도 관문 실행기"; return 0; }; fi
  local f; f=$(( $(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  [ "$f" -lt "$NEED_GB" ] && { echo "여유 ${f} GB < ${NEED_GB}"; return 0; }
  return 1
}
# ---------------------------------------------------------------- 대기
if [ -f $O/.gpu ]; then GPU=$(cat $O/.gpu); log "이전에 고른 GPU$GPU 로 이어 함"; else
  log "=== MeanFlow 관문 대기 시작(후보 GPU $CANDS, 필요 ${NEED_GB} GB, 연속 3 회 확인) ==="
  declare -A OK=(); t0=$(date +%s); GPU=""
  while [ -z "$GPU" ]; do
    guard
    [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && { log "최대 대기 ${MAX_WAIT_H} h 초과 → 끝(시작 안 함)"; echo MF_WAIT_TIMEOUT >> $O/run.log; exit 5; }
    msg=""
    for g in $CANDS; do
      if w=$(why_busy $g); then OK[$g]=0; msg="$msg GPU$g($w)"; else OK[$g]=$(( ${OK[$g]:-0} + 1 )); msg="$msg GPU$g(빔 ${OK[$g]}/3)"
        [ ${OK[$g]} -ge 3 ] && { GPU=$g; break; }; fi
    done
    [ -n "$GPU" ] && break
    log "대기:$msg → 600 초 뒤"; sleep 600
  done
  echo $GPU > $O/.gpu
fi
echo "$NEED_GB $(date +%s)" > $O/claims/gpu$GPU.$$
export CUDA_VISIBLE_DEVICES=$GPU
case $GPU in 0) export HIPAD_ALLOW_GPU0=1 ;; 2) export EPDMS92_ALLOW_GPU2=1 ;; 3) export HEADROOM_ALLOW_GPU=3 ;; *) log "GPU$GPU 불허"; exit 1 ;; esac
log "GPU$GPU 확보 → 시작(claim $O/claims/gpu$GPU.$$)"
run_jobs() {  # 동시 $1 개, "이름|표식|명령"…
  local slots=$1; shift
  local -a Q=("$@"); local -A P=(); local rc=0 i=0 name mark cmd pid rest
  while [ $i -lt ${#Q[@]} ] || [ ${#P[@]} -gt 0 ]; do
    guard
    while [ $i -lt ${#Q[@]} ] && [ ${#P[@]} -lt $slots ]; do
      name=${Q[$i]%%|*}; rest=${Q[$i]#*|}; mark=${rest%%|*}; cmd=${rest#*|}; i=$((i + 1))
      if [ -f "$mark" ]; then log "$name 이미 끝남"; continue; fi
      setsid bash -c "$cmd" >> $O/$name.log 2>&1 < /dev/null &
      pid=$!; P[$pid]="$name|$mark"; PGS="$PGS $pid"; log "$name 시작(PGID $pid)"
      sleep 20
    done
    sleep 60
    for pid in "${!P[@]}"; do
      if ! kill -0 $pid 2>/dev/null; then
        wait $pid; local r=$?; name=${P[$pid]%%|*}; mark=${P[$pid]#*|}; unset "P[$pid]"
        if [ $r = 0 ] && [ -f "$mark" ]; then log "$name 끝"; else log "$name 실패 rc=$r(표식 $mark) → 중지"; rc=1; fi
      fi
    done
    if [ $rc != 0 ]; then kill_all; return 1; fi
  done
  return 0
}
train_cmd() {  # train_cmd <cfg> <wd> <seed> [추가 cfg-options…] — 신호 종료(rc ≥ 128)만 latest.pth 에서 최대 2 회 재개, 수치 문제는 재개 안 함
  local cfg=$1 wd=$2 s=$3; shift 3
  echo "mkdir -p $wd; try=0; while :; do a=(--no-validate --work-dir $wd --seed $s --cfg-options data.workers_per_gpu=6 $*); \
[ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth); $PY tools/train.py $cfg \"\${a[@]}\" > $wd/train_try\$try.log 2>&1; rc=\$?; \
[ \$rc = 0 ] && exit 0; grep -qiE 'FloatingPointError|non-finite|nan or inf|비유한|동결 검사 실패|FreezeParamsHook:' $wd/train_try\$try.log && exit \$rc; \
[ \$rc -ge 128 ] && [ \$try -lt 2 ] || exit \$rc; try=\$((try+1)); sleep 60; done"
}
# ---------------------------------------------------------------- 0) CPU 시험 + GPU 스모크
if [ ! -f $O/.smoke_ok ]; then
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY tools/verify_meanflow/test_plan_meanflow_cpu.py > $O/cputest.log 2>&1 || { log "CPU 시험 실패($O/cputest.log)"; exit 1; }
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY tools/verify_meanflow/check_cfgs_cpu.py > $O/cfgcheck.log 2>&1 || { log "config 검사 실패($O/cfgcheck.log)"; exit 1; }
  log "CPU 시험·config 검사 통과"
  S=$O/smoke; CK0=results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth
  DUMP="env HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/epdms92/dump_chain_windows_map.py"
  run_jobs 5 \
    "smk_base|$S/base20/DONE|$DUMP $TCFG $CK0 --chains $CH --out $S/base20 --start $START --count 20 --workers 1 --max-gpu-gb 4" \
    "smk_off|$S/off20/DONE|$DUMP $D/test_mf_off.py $CK0 --chains $CH --out $S/off20 --start $START --count 20 --workers 1 --max-gpu-gb 4" \
    "smk_tr_mf|$S/tr_mf/iter_12.pth|$(train_cmd $D/ft_mf_s0.py $S/tr_mf 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)" \
    "smk_tr_ctrl|$S/tr_ctrl/iter_12.pth|$(train_cmd $D/ft_ctrl_s0.py $S/tr_ctrl 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)" \
    "smk_tr_gmn|$S/tr_gmn/iter_12.pth|$(train_cmd $D/ft_gmn_s0.py $S/tr_gmn 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)" \
    || { log "스모크 실패"; exit 1; }
  $PY - $S <<'PYEOF' 2>&1 | tee -a $O/run.log || { log "스모크 판정 실패"; exit 1; }
import sys, json, glob, math, numpy as np
S = sys.argv[1]
a, b = np.load(f"{S}/base20/modes.npz"), np.load(f"{S}/off20/modes.npz")
keys = ["tokens", "modes16", "poses16", "raw16", "resc16", "feat16", "veto16", "sel"]
bad = [k for k in keys if not np.array_equal(a[k], b[k])]
assert not bad, f"꺼짐 검사 실패(비트 다름): {bad}"
print(f"[스모크] 꺼짐 검사: {keys} 20 창 비트 동일")
for arm in ("mf", "gmn", "ctrl"):
    js = sorted(glob.glob(f"{S}/tr_{arm}/*.log.json"))[-1]
    rec = [json.loads(l) for l in open(js) if '"mode": "train"' in l]
    assert len(rec) >= 12, (arm, len(rec))
    for r in rec:
        for k, v in r.items():
            if "loss" in k and isinstance(v, float):
                assert math.isfinite(v), (arm, k, v)
    if arm != "ctrl":
        assert all("plan_loss_meanflow" in r for r in rec), "plan_loss_meanflow 없음"
    print(f"[스모크] {arm} 학습 12 iter 손실 유한, 최대 메모리 {max(r['memory'] for r in rec)} MiB"
          + (f", plan_loss_meanflow {rec[0]['plan_loss_meanflow']:.4f} → {rec[-1]['plan_loss_meanflow']:.4f}" if arm != "ctrl" else ""))
PYEOF
  touch $O/.smoke_ok
fi
# ---------------------------------------------------------------- 1) 학습 9 개(동시 6 — 메모리; 남은 3 개는 자리가 나면)
J=()
for s in 0 1 2; do for arm in ctrl mf gmn; do
  wd=$O/runs/${arm}_s$s
  J+=("train_${arm}_s$s|$wd/iter_$IT.pth|$(train_cmd $D/ft_${arm}_s$s.py $wd $s)")
done; done
run_jobs 6 "${J[@]}" || { echo MF_TRAIN_FAILED >> $O/run.log; exit 1; }
# ---------------------------------------------------------------- 2) EMA 변환
for s in 0 1 2; do for arm in ctrl mf gmn; do
  wd=$O/runs/${arm}_s$s
  [ -f $wd/iter_${IT}_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd $IT --config $D/ft_${arm}_s$s.py >> $O/ema.log 2>&1 \
    || { log "EMA 변환 실패 $wd"; exit 1; }
done; done
log "학습·EMA 변환 끝"
# ---------------------------------------------------------------- 3) 덤프(결정적)
J=()
for s in 0 1 2; do for arm in ctrl mf gmn; do
  cfg=$TCFG; [ $arm = mf ] && cfg=$MCFG; [ $arm = gmn ] && cfg=$D/test_gmn.py
  J+=("dump_${arm}_s$s|$O/dump/${arm}_s$s/DONE|env HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/epdms92/dump_chain_windows_map.py $cfg $O/runs/${arm}_s$s/iter_${IT}_ema.pth --chains $CH --out $O/dump/${arm}_s$s --start $START --count $COUNT --workers 4 --max-gpu-gb 4")
done; done
run_jobs 6 "${J[@]}" || { echo MF_DUMP_FAILED >> $O/run.log; exit 1; }
rm -f $O/claims/gpu$GPU.$$
log "덤프 끝 — GPU$GPU 반환(claim 삭제)"
# ---------------------------------------------------------------- 4) CPU 채점
J=()
for s in 0 1 2; do for arm in ctrl mf gmn; do
  d=$O/dump/${arm}_s$s
  J+=("score_${arm}_s$s|$d/score/scores.npz|source scripts/navsim/navsim_env.sh >/dev/null 2>&1; CUDA_VISIBLE_DEVICES='' \$NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes $d/modes.npz --out $d/score --workers 6")
done; done
run_jobs 3 "${J[@]}" || { echo MF_SCORE_FAILED >> $O/run.log; exit 1; }
# ---------------------------------------------------------------- 5) 판정(G1)
CUR="s0=results/navsim_ec_consistency_20261123/tune_s0"
( source scripts/navsim/navsim_env.sh >/dev/null 2>&1; CUDA_VISIBLE_DEVICES="" $NAVSIM_PY tools/navsim/meanflow/gate_mf.py --root $O --arms mf,gmn --cur "$CUR" --out $O/decision.json ) 2>&1 | tee -a $O/run.log \
  || { log "판정 실패"; exit 1; }
echo MF_GATE_DONE >> $O/run.log
log "=== MeanFlow 관문 G1 끝 — $O/decision.json. 다음 단계(G2·held·navtest)는 사용자 승인 뒤 ==="
