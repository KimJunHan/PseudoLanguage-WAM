#!/bin/bash
# 신규(2026-12-01): MeanFlow G1b(학습안 T2 + 운동학 손실) 실행기 — 설계·사전 등록 docs/teacher_linked_splat_meanflow_20261201.md §10.
#   사용자 승인 12-01 "MeanFlow 개선 3번 경로 바로 진행": GPU0 만(공용), CARLA 금지, 스모크 먼저, 사본 실행, skip 금지.
#   G1 실행기(results/meanflow_20261130/run.1130_1954.sh)의 구조를 따른 새 파일(그 파일은 고치지 않음).
#   실행: cp 이 파일 results/meanflow_t2_20261201/run.<시각>.sh && setsid nohup bash <사본> > results/meanflow_t2_20261201/runner.out 2>&1 < /dev/null &
#   중지: touch results/meanflow_t2_20261201/STOP (60 초 안에 우리 작업 그룹 종료)
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset HEADROOM_ALLOW_GPU EPDMS92_ALLOW_GPU2 HIPAD_DAF_DETERMINISTIC
export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1
GPU=0
O=results/meanflow_t2_20261201
mkdir -p $O/runs $O/dump $O/smoke
exec 9>"$O/.lock"; flock -n 9 || { echo "이미 실행 중($O/.lock)"; exit 1; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
D=configs/navsim/v2_teacher/meanflow_t2_20261201
CH=results/navsim_epdms90_20261123/chains_ext.npz
START=27203; COUNT=9002
IT=6456
NEED_GB=${NEED_GB:-90}
MAX_WAIT_H=${MAX_WAIT_H:-24}
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 15; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
devlost() { grep -rho --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
carla0() { pgrep -af "CarlaUE4" | grep -v pgrep | grep -qE "graphicsadapter=0( |$)"; }
guard() {
  [ -f $O/STOP ] && { log "STOP 파일 → 중지"; kill_all; echo T2_STOPPED >> $O/run.log; exit 3; }
  local n; n=$(devlost)
  [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 중지"; kill_all; echo T2_DEVLOST >> $O/run.log; exit 4; }
  carla0 && { log "GPU0 에 CarlaUE4 → 중지(GPU0 CARLA 금지)"; kill_all; echo T2_CARLA >> $O/run.log; exit 4; }
  return 0
}
free_gb() { echo $(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
# ---------------------------------------------------------------- 대기(여유 메모리·CARLA 없음, 10 분 간격 연속 2 회)
ok=0; t0=$(date +%s)
while [ $ok -lt 2 ]; do
  [ -f $O/STOP ] && { log "STOP(대기 중)"; exit 3; }
  [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && { log "최대 대기 초과"; echo T2_WAIT_TIMEOUT >> $O/run.log; exit 5; }
  f=$(free_gb)
  if carla0 || [ "$f" -lt "$NEED_GB" ]; then ok=0; log "대기: GPU0 여유 ${f} GB(필요 ${NEED_GB}), CARLA $(carla0 && echo 있음 || echo 없음) → 600 초"; sleep 600
  else ok=$((ok + 1)); log "GPU0 여유 ${f} GB 확인 $ok/2"; [ $ok -lt 2 ] && sleep 600; fi
done
log "=== GPU0 시작 ==="
run_jobs() {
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
train_cmd() {  # 신호 종료(rc ≥ 128)만 latest.pth 에서 최대 2 회 재개, 수치 문제는 재개 안 함
  local cfg=$1 wd=$2 s=$3; shift 3
  echo "mkdir -p $wd; try=0; while :; do a=(--no-validate --work-dir $wd --seed $s --cfg-options data.workers_per_gpu=6 $*); \
[ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth); $PY tools/train.py $cfg \"\${a[@]}\" > $wd/train_try\$try.log 2>&1; rc=\$?; \
[ \$rc = 0 ] && exit 0; grep -qiE 'FloatingPointError|non-finite|nan or inf|비유한|동결 검사 실패|FreezeParamsHook:' $wd/train_try\$try.log && exit \$rc; \
[ \$rc -ge 128 ] && [ \$try -lt 2 ] || exit \$rc; try=\$((try+1)); sleep 60; done"
}
DUMP="env HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/epdms92/dump_chain_windows_map.py"
# ---------------------------------------------------------------- 0) CPU 시험 + 1) GPU 스모크
if [ ! -f $O/.smoke_ok ]; then
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY tools/verify_meanflow/test_plan_meanflow_t2_cpu.py > $O/cputest.log 2>&1 || { log "CPU 시험 실패($O/cputest.log)"; exit 1; }
  log "CPU 시험 통과"
  S=$O/smoke; CK0=results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth
  run_jobs 5 \
    "smk_tr_G|$S/tr_G/iter_12.pth|$(train_cmd $D/ft_G_s0.py $S/tr_G 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)" \
    "smk_tr_S|$S/tr_S/iter_12.pth|$(train_cmd $D/ft_S_s0.py $S/tr_S 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)" \
    "smk_tr_O|$S/tr_O/iter_12.pth|$(train_cmd $D/ft_O_s0.py $S/tr_O 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)" \
    || { log "스모크 학습 실패"; echo T2_SMOKE_FAILED >> $O/run.log; exit 1; }
  run_jobs 2 \
    "smk_dump_G|$S/dump_G/DONE|$DUMP $D/test_G.py $S/tr_G/iter_12.pth --chains $CH --out $S/dump_G --start $START --count 20 --workers 1 --max-gpu-gb 4" \
    "smk_dump_S|$S/dump_S/DONE|$DUMP $D/test_S.py $S/tr_S/iter_12.pth --chains $CH --out $S/dump_S --start $START --count 20 --workers 1 --max-gpu-gb 4" \
    || { log "스모크 덤프 실패"; echo T2_SMOKE_FAILED >> $O/run.log; exit 1; }
  $PY - $S <<'PYEOF' 2>&1 | tee -a $O/run.log; [ ${PIPESTATUS[0]} = 0 ] || { log "스모크 판정 실패"; echo T2_SMOKE_FAILED >> $O/run.log; exit 1; }
import sys, json, glob, math, numpy as np
S = sys.argv[1]
for arm in ("G", "S", "O"):
    js = sorted(glob.glob(f"{S}/tr_{arm}/*.log.json"))[-1]
    rec = [json.loads(l) for l in open(js) if '"mode": "train"' in l]
    assert len(rec) >= 12, (arm, len(rec))
    for r in rec:
        for k, v in r.items():
            if ("loss" in k or k.startswith("plan_mf")) and isinstance(v, float):
                assert math.isfinite(v), (arm, k, v)
    need = ["plan_loss_meanflow", "plan_loss_mf_kin", "plan_mf_dv_start"] + (["plan_mf_t2_gate"] if arm != "O" else [])
    for k in need:
        assert all(k in r for r in rec), (arm, k)
    print(f"[스모크] {arm} 12 iter 유한, 최대 메모리 {max(r['memory'] for r in rec)} MiB, mf {rec[0]['plan_loss_meanflow']:.4f}→{rec[-1]['plan_loss_meanflow']:.4f}, "
          f"kin {rec[0]['plan_loss_mf_kin']:.4f}→{rec[-1]['plan_loss_mf_kin']:.4f}, dv {rec[-1]['plan_mf_dv_start']:.3f}"
          + (f", |g| {rec[-1]['plan_mf_t2_gate']:.2e}" if arm != "O" else ""))
a, b = np.load(f"{S}/dump_G/modes.npz"), np.load(f"{S}/dump_S/modes.npz")
assert np.array_equal(a["tokens"], b["tokens"]) and len(a["tokens"]) == 20
for k in ("poses16", "resc16", "feat16"):
    assert np.isfinite(a[k]).all() and np.isfinite(b[k]).all(), k
print(f"[스모크] 덤프 G·S 20 창 유한, poses 차 최대 {np.abs(a['poses16'] - b['poses16']).max():.3e} m(다른 가중치·교사 → 0 아님이 정상)")
PYEOF
  touch $O/.smoke_ok
fi
# ---------------------------------------------------------------- 2) 학습 9 개(동시 6)
J=()
for s in 0 1 2; do for arm in G S O; do
  wd=$O/runs/${arm}_s$s
  J+=("train_${arm}_s$s|$wd/iter_$IT.pth|$(train_cmd $D/ft_${arm}_s$s.py $wd $s)")
done; done
run_jobs 6 "${J[@]}" || { echo T2_TRAIN_FAILED >> $O/run.log; exit 1; }
# ---------------------------------------------------------------- 3) EMA 변환
for s in 0 1 2; do for arm in G S O; do
  wd=$O/runs/${arm}_s$s
  [ -f $wd/iter_${IT}_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd $IT --config $D/ft_${arm}_s$s.py >> $O/ema.log 2>&1 \
    || { log "EMA 변환 실패 $wd"; exit 1; }
done; done
log "학습·EMA 변환 끝"
# ---------------------------------------------------------------- 4) 덤프(결정적, G1 과 같은 창)
J=()
for s in 0 1 2; do for arm in G S O; do
  J+=("dump_${arm}_s$s|$O/dump/${arm}_s$s/DONE|$DUMP $D/test_${arm}.py $O/runs/${arm}_s$s/iter_${IT}_ema.pth --chains $CH --out $O/dump/${arm}_s$s --start $START --count $COUNT --workers 4 --max-gpu-gb 4")
done; done
run_jobs 6 "${J[@]}" || { echo T2_DUMP_FAILED >> $O/run.log; exit 1; }
log "덤프 끝 — GPU0 반환"
# ---------------------------------------------------------------- 5) CPU 채점
J=()
for s in 0 1 2; do for arm in G S O; do
  d=$O/dump/${arm}_s$s
  J+=("score_${arm}_s$s|$d/score/scores.npz|source scripts/navsim/navsim_env.sh >/dev/null 2>&1; CUDA_VISIBLE_DEVICES='' \$NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes $d/modes.npz --out $d/score --workers 6")
done; done
run_jobs 3 "${J[@]}" || { echo T2_SCORE_FAILED >> $O/run.log; exit 1; }
# ---------------------------------------------------------------- 6) 판정(G1b, 사전 등록 §10.3)
( source scripts/navsim/navsim_env.sh >/dev/null 2>&1; CUDA_VISIBLE_DEVICES="" $NAVSIM_PY tools/navsim/meanflow_t2/gate_g1b.py --root $O --out $O/decision.json ) 2>&1 | tee -a $O/run.log \
  || { log "판정 실패"; exit 1; }
echo T2_GATE_DONE >> $O/run.log
log "=== G1b 끝 — $O/decision.json. 다음 단계는 사용자 승인 뒤 ==="
