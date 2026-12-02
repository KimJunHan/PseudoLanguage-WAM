#!/bin/bash
# 신규(2026-12-01): GGS-N(nuScenes) 관문 대기기 + 실행기 원본 — 사전 등록 docs/ggs_planner_design_20261201.md §4.2, 준비 docs/ggs_nusc_b2d_prep_20261201.md.
#   **기동 금지 — GGS-G1(NAVSIM) 통과 + 사용자 승인 뒤에만.** 구조는 scripts/navsim/run_ggs_gate_20261201.sh(읽기만)를 따른 새 파일.
#   실행은 사본으로(원본 편집 대상, 실행 중 사본 편집 금지):
#     cp scripts/nuscenes/run_ggs_nusc_20261201.sh results/ggs_nusc_20261201/run.<시각>.sh
#     NUSC_GGS_GPU=<g> setsid nohup bash results/ggs_nusc_20261201/run.<시각>.sh > results/ggs_nusc_20261201/runner.out 2>&1 < /dev/null &
#   중지: touch results/ggs_nusc_20261201/STOP
#   [기동 조건 — 60 초 간격 연속 3 회] GPU 여유 ≥ NEED_GB, 그 GPU 에 CarlaUE4 없음. GPU 는 NUSC_GGS_GPU 로 반드시 지정(기본값 없음 — 배정은 사용자 결정).
#   [단계 — 표식 파일로 이어 하기, 실패는 그 자리에서 멈춤(재시도·건너뛰기 없음)]
#     0) CPU 시험 4 종(test_ggs_nusc_cpu·check_cfgs_ggs_nusc_cpu·test_gate_ggs_nusc_cpu + NAVSIM test_ggs_cpu)
#     1) 스모크: (i) 덤프 20 표본 — 4 군 평가 config + 같은 시작 가중치(최종 s0 EMA, MeanFlow 머리 같은 시드 초기화, GGS 게이트 0)의 plan·cls·reg 비트 동일
#        (ii) 학습 12 iter × 4 군 동시: 손실 유한·GGS 키, 최대 메모리·반복 시간 none 대비 +10 % 넘으면 멈춤.
#     2) 본 학습 12 개(4 군 × 3 시드, ITERS) — 동시 수 = min(6, ⌊(여유 − MARGIN) / (스모크 최대 × 1.3 + 1.5 GB)⌋)
#     3) EMA 변환 → 4) 덤프 12 개(겹 B 장면 stride 4, 3,536 표본, 결정적) → 5) 판정 tools/nuscenes/ggs/gate_ggs_nusc.py(§4.2).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset HIPAD_ALLOW_GPU0 HIPAD_DAF_DETERMINISTIC
GPU=${NUSC_GGS_GPU:?NUSC_GGS_GPU 를 지정(사용자 배정)}
O=results/ggs_nusc_20261201
mkdir -p $O/runs $O/dump $O/smoke
exec 9>"$O/.lock"; flock -n 9 || { echo "이미 실행 중($O/.lock)"; exit 1; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
D=configs/nuscenes/v2_teacher/ggs_20261201
IT=$($PY -c "from mmcv import Config; print(Config.fromfile('$D/ft_none_s0.py').runner.max_iters)" 2>/dev/null | tail -1)
NEED_GB=${NEED_GB:-60}
MARGIN_GB=${MARGIN_GB:-8}
MAX_WAIT_H=${MAX_WAIT_H:-48}
ARMS="none G Gshuf Goff"
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
[ "$GPU" = 0 ] && export HIPAD_ALLOW_GPU0=1
export CUDA_VISIBLE_DEVICES=$GPU
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 15; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
carla_here() { pgrep -af "CarlaUE4" | grep -v pgrep | grep -qE "graphicsadapter=$GPU( |$)"; }
free_gb() { echo $(( $(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
gpu_state() {
  local u n used
  u=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader)
  n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  used=$(nvidia-smi -i $GPU --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1)
  echo "GPU$GPU 연산 프로세스 $n, 사용 MiB·이용률 % = $used"
}
guard() {
  [ -f $O/STOP ] && { log "STOP 파일 → 중지"; kill_all; echo GGSN_STOPPED >> $O/run.log; exit 3; }
  carla_here && { log "GPU$GPU 에 CarlaUE4 → 중지"; kill_all; echo GGSN_CARLA >> $O/run.log; exit 4; }
  return 0
}
ok=0; t0=$(date +%s)
log "=== GGS-N 대기 시작(GPU$GPU, 필요 ${NEED_GB} GB, ${IT} iter) ==="
while [ $ok -lt 3 ]; do
  [ -f $O/STOP ] && { log "STOP(대기 중)"; exit 3; }
  [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && { log "최대 대기 초과 → 끝"; echo GGSN_WAIT_TIMEOUT >> $O/run.log; exit 5; }
  f=$(free_gb)
  if carla_here || [ "$f" -lt "$NEED_GB" ]; then ok=0; [ $(( ($(date +%s) - t0) % 600 )) -lt 60 ] && log "대기: 여유 ${f} GB; $(gpu_state)"
  else ok=$((ok + 1)); log "확인 $ok/3: 여유 ${f} GB; $(gpu_state)"; fi
  [ $ok -lt 3 ] && sleep 60
done
run_jobs() {  # 동시 $1 개, "이름|표식|명령"…
  local slots=$1; shift
  local -a Q=("$@"); local -A P=(); local rc=0 i=0 name mark cmd pid rest tl=$(date +%s)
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
    [ $(( $(date +%s) - tl )) -ge 600 ] && { log "상태: 실행 중 ${#P[@]} 개; $(gpu_state)"; tl=$(date +%s); }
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
train_cmd() {  # 신호 종료(rc ≥ 128)만 latest.pth 에서 최대 2 회 재개, 수치 문제는 재개 안 함(NAVSIM 실행기와 같은 규칙)
  local cfg=$1 wd=$2 s=$3; shift 3
  echo "mkdir -p $wd; try=0; while :; do a=(--no-validate --work-dir $wd --seed $s --cfg-options data.workers_per_gpu=6 $*); \
[ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth); $PY tools/train.py $cfg \"\${a[@]}\" > $wd/train_try\$try.log 2>&1; rc=\$?; \
[ \$rc = 0 ] && exit 0; grep -qiE 'FloatingPointError|non-finite|nan or inf|비유한|동결 검사 실패|FreezeParamsHook:' $wd/train_try\$try.log && exit \$rc; \
[ \$rc -ge 128 ] && [ \$try -lt 2 ] || exit \$rc; try=\$((try+1)); sleep 60; done"
}
DUMP="env HIPAD_DAF_DETERMINISTIC=1 $PY tools/nuscenes/ggs/dump_eval_nusc.py"
INIT0=results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth
if [ ! -f $O/.smoke_ok ]; then
  for t in tools/verify_ggs_nusc/test_ggs_nusc_cpu.py tools/verify_ggs_nusc/check_cfgs_ggs_nusc_cpu.py tools/verify_ggs_nusc/test_gate_ggs_nusc_cpu.py tools/verify_ggs/test_ggs_cpu.py; do
    guard; n=$(basename $t .py)
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY $t > $O/cpu_$n.log 2>&1 || { log "CPU 시험 실패 $t"; echo GGSN_CPU_FAILED >> $O/run.log; exit 1; }
  done
  log "CPU 시험 4 종 통과"
  S=$O/smoke; J=()
  for a in $ARMS; do J+=("smk_dump_$a|$S/d_$a/DONE|$DUMP $D/test_$a.py $INIT0 --out $S/d_$a --max_samples 20 --workers 1"); done
  run_jobs 4 "${J[@]}" || { log "스모크 덤프 실패"; echo GGSN_SMOKE_FAILED >> $O/run.log; exit 1; }
  J=()
  for a in $ARMS; do J+=("smk_tr_$a|$S/tr_$a/iter_12.pth|$(train_cmd $D/ft_${a}_s0.py $S/tr_$a 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)"); done
  log "스모크 학습 시작 전: $(gpu_state)"
  run_jobs 4 "${J[@]}" || { log "스모크 학습 실패"; echo GGSN_SMOKE_FAILED >> $O/run.log; exit 1; }
  $PY - $S <<'PYEOF' 2>&1 | tee -a $O/run.log; [ ${PIPESTATUS[0]} = 0 ] || { log "스모크 판정 실패"; echo GGSN_SMOKE_FAILED >> $O/run.log; exit 1; }
import sys, json, glob, math, numpy as np, torch
S = sys.argv[1]
ref = torch.load(f"{S}/d_none/dump.pt", map_location="cpu", weights_only=False)["samples"]
assert len(ref) == 20
for arm in ("G", "Gshuf", "Goff"):
    b = torch.load(f"{S}/d_{arm}/dump.pt", map_location="cpu", weights_only=False)["samples"]
    bad = [k for k in ("plan", "cls", "reg") if not all(np.array_equal(x[k], y[k]) for x, y in zip(ref, b))]
    assert not bad and [x["token"] for x in ref] == [y["token"] for y in b], f"{arm}: 게이트 0 덤프가 none 과 다름 {bad}"
    print(f"[스모크] {arm} 게이트 0 덤프 20 표본 = none 비트 동일(plan·cls·reg)")
def stat(arm):
    js = sorted(glob.glob(f"{S}/tr_{arm}/*.log.json"))[-1]
    rec = [json.loads(l) for l in open(js) if '"mode": "train"' in l]
    assert len(rec) >= 12, (arm, len(rec))
    for x in rec:
        for k, v in x.items():
            if ("loss" in k or k.startswith("plan_ggs") or k.startswith("plan_meanflow")) and isinstance(v, float):
                assert math.isfinite(v), (arm, k, v)
    need = ["plan_loss_meanflow"] + (["plan_loss_ggs_rec", "plan_ggs_gate", "plan_ggs_n_valid"] if arm != "none" else [])
    for k in need:
        assert all(k in x for x in rec), (arm, k)
    return rec, max(x["memory"] for x in rec), float(np.mean([x["time"] for x in rec[2:12]]))
rm, mm, tm = stat("none")
print(f"[스모크] none: 최대 메모리 {mm} MiB, 반복 {tm:.3f} s")
out = dict(none=dict(mem=mm, time=tm)); over = []
for arm in ("G", "Gshuf", "Goff"):
    rec, m, t = stat(arm)
    out[arm] = dict(mem=m, time=t, n_valid=rec[-1]["plan_ggs_n_valid"])
    print(f"[스모크] {arm}: 메모리 {m} MiB({m / mm - 1:+.1%}), 반복 {t:.3f} s({t / tm - 1:+.1%}), L_rec {rec[-1]['plan_loss_ggs_rec']:.4f}, 유효 Gaussian {rec[-1]['plan_ggs_n_valid']:.1f}")
    if m > 1.10 * mm or t > 1.10 * tm:
        over.append(arm)
json.dump(out, open(f"{S}/smoke_cost.json", "w"), indent=1)
assert not over, f"none 대비 +10 % 초과: {over} → 멈춤(원인 수정 뒤 다시)"
PYEOF
  touch $O/.smoke_ok
fi
PEAK_MIB=$($PY -c "import json; d=json.load(open('$O/smoke/smoke_cost.json')); print(max(v['mem'] for v in d.values()))")
PER_GB=$($PY -c "print(int(-(-($PEAK_MIB * 1.3 / 1024 + 1.5) // 1)))")
F=$(free_gb); SLOTS=$(( (F - MARGIN_GB) / PER_GB )); [ $SLOTS -gt 6 ] && SLOTS=6
log "본 학습: 작업당 ${PER_GB} GB, 여유 ${F} GB → 동시 ${SLOTS}; $(gpu_state)"
[ $SLOTS -ge 1 ] || { log "동시 실행 수 0 → 멈춤"; echo GGSN_NO_ROOM >> $O/run.log; exit 6; }
J=()
for s in 0 1 2; do for a in $ARMS; do
  wd=$O/runs/${a}_s$s; J+=("train_${a}_s$s|$wd/iter_$IT.pth|$(train_cmd $D/ft_${a}_s$s.py $wd $s)")
done; done
run_jobs $SLOTS "${J[@]}" || { echo GGSN_TRAIN_FAILED >> $O/run.log; exit 1; }
for s in 0 1 2; do for a in $ARMS; do
  guard; wd=$O/runs/${a}_s$s
  [ -f $wd/iter_${IT}_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd $IT --config $D/ft_${a}_s$s.py >> $O/ema.log 2>&1 \
    || { log "EMA 변환 실패 $wd"; echo GGSN_EMA_FAILED >> $O/run.log; exit 1; }
done; done
log "학습·EMA 변환 끝"
J=()
for s in 0 1 2; do for a in $ARMS; do
  J+=("dump_${a}_s$s|$O/dump/${a}_s$s/DONE|$DUMP $D/test_$a.py $O/runs/${a}_s$s/iter_${IT}_ema.pth --out $O/dump/${a}_s$s --workers 4")
done; done
DSLOTS=$SLOTS; [ $DSLOTS -lt 3 ] && DSLOTS=3
run_jobs $DSLOTS "${J[@]}" || { echo GGSN_DUMP_FAILED >> $O/run.log; exit 1; }
log "덤프 끝 — GPU$GPU 사용 끝; $(gpu_state)"
CUDA_VISIBLE_DEVICES="" $PY tools/nuscenes/ggs/gate_ggs_nusc.py --root $O --out $O/decision.json 2>&1 | tee -a $O/run.log; [ ${PIPESTATUS[0]} = 0 ] || { log "판정 실패"; echo GGSN_GATE_FAILED >> $O/run.log; exit 1; }
echo GGSN_GATE_DONE >> $O/run.log
log "=== GGS-N 끝 — $O/decision.json. val 1 회 판정 등 다음 단계는 사용자 승인 뒤 ==="
