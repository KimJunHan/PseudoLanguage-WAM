#!/bin/bash
# 신규(2026-12-01): GGS-G1 관문(교사 기반 Gaussian 특징 splatting) 대기기 + 실행기 원본 — 사전 등록 docs/ggs_planner_design_20261201.md §4.1, 계획 §6.
#   사용자 승인 12-01 19 시 "GGS 관문 진행". 사용자 결정 12-01 19 시(상위 에이전트 전달): GPU3 진단(CARLA)을 기다리지 않는다 —
#   CARLA 없는 GPU(기본 0, 또는 2)에서 다른 작업(GPU0 MeanFlow G1b, GPU2 nuScenes)과 **동시 실행 허용**, 대신 동시 실행 중 실측 메모리·반복 시간을 로그에 남긴다.
#   구조는 G1 실행기(scripts/navsim/run_meanflow_gate_20261130.sh)·T2 실행기를 따른 새 파일(그 파일들은 고치지 않음).
#   실행은 사본으로(이 원본은 편집 대상, 실행 중 사본은 편집 금지):
#     cp scripts/navsim/run_ggs_gate_20261201.sh results/ggs_20261201/run.<시각>.sh
#     GGS_GPU=0 setsid nohup bash results/ggs_20261201/run.<시각>.sh > results/ggs_20261201/runner.out 2>&1 < /dev/null &
#   중지: touch results/ggs_20261201/STOP (대기 중이면 바로, 실행 중이면 60 초 안에 우리 작업 그룹 종료 — 새 단계 시작 안 함)
#
#   [기동 조건 — 60 초 간격 연속 3 회 모두]  (a) GPU$GGS_GPU 여유 메모리 ≥ NEED_GB(스모크 단계 필요량 + 여유), (b) 그 GPU 에 CarlaUE4 없음.
#     GPU1 은 금지(B2D CARLA). 실행 중 그 GPU 에 CarlaUE4 가 뜨면 즉시 중지(NAVSIM 학습 GPU 에서 CARLA 를 돌리지 않음 — VK_ERROR_DEVICE_LOST 위험).
#     다른 GPU 의 작업은 건드리지 않는다(우리 작업 그룹만 종료).
#   [단계 — 표식 파일로 이어 하기, 실패는 그 자리에서 멈춤(재시도·건너뛰기 없음)]
#     0) CPU 시험 4 종(tools/verify_ggs/test_ggs_cpu.py·test_ggs_decoder_cpu.py·test_gate_ggs_cpu.py·check_cfgs_ggs_cpu.py)
#     1) 스모크(≈ 30 분): (i) 덤프 20 창 — mf 평가 config + mf_s0 EMA 와 G·Gshuf·Goff 평가 config + 같은 mf_s0 EMA(GGS 게이트 0 시작)가
#        modes16·poses16·raw16·resc16·feat16·veto16·sel 비트 동일, mf 20 창 = 저장된 G1 mf_s0 덤프 앞 20 창(none 재사용 근거)
#        (ii) 학습 12 iter × (mf 기준 + G·Gshuf·Goff), 동시에 띄워 같은 조건: 손실 유한·GGS 키 있음, 최대 메모리·반복 시간(iter 3–12 평균)이
#        mf 대비 +10 % 를 넘으면 멈춤(원인 수정 대상). 이때 GPU 의 다른 작업 메모리·연산 프로세스 수를 함께 기록.
#     2) 본 학습 9 개(3 군 × 3 시드, 6,456 iter) — 동시 실행 수 = min(6, ⌊(현재 여유 − 여유분) / (스모크 최대 메모리 × 1.3 + 1.5 GB)⌋), 0 이면 멈춤.
#     3) EMA 변환 → 4) 덤프 9 개(navtrain 옛 tune 사슬 창 9,002, 결정적) → 5) CPU 채점 → 6) 판정 tools/navsim/ggs/gate_ggs.py(none = G1 mf 재사용).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset HIPAD_ALLOW_GPU0 HEADROOM_ALLOW_GPU EPDMS92_ALLOW_GPU2 HIPAD_DAF_DETERMINISTIC
GPU=${GGS_GPU:-0}
O=results/ggs_20261201
mkdir -p $O/runs $O/dump $O/smoke
exec 9>"$O/.lock"; flock -n 9 || { echo "이미 실행 중($O/.lock)"; exit 1; }
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
D=configs/navsim/v2_teacher/ggs_20261201
MFD=configs/navsim/v2_teacher/meanflow_20261130
MFR=results/meanflow_20261130
CH=results/navsim_epdms90_20261123/chains_ext.npz
START=27203; COUNT=9002
IT=6456
NEED_GB=${NEED_GB:-50}          # 스모크: 학습 4 개(각 ≈ 9 GB, mf 실측 8.9 GB 할당) + 덤프 + 여유
MARGIN_GB=${MARGIN_GB:-8}       # 본 단계 동시 실행 수 계산 때 남겨 둘 여유(다른 작업 증가분)
MAX_WAIT_H=${MAX_WAIT_H:-48}
ARMS="G Gshuf Goff"
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
case $GPU in 0) export HIPAD_ALLOW_GPU0=1 ;; 2) export EPDMS92_ALLOW_GPU2=1 ;; 3) export HEADROOM_ALLOW_GPU=3 ;; *) log "GPU$GPU 불허(GPU1 = B2D CARLA)"; exit 1 ;; esac
export CUDA_VISIBLE_DEVICES=$GPU
PGS=""
kill_all() { for g in $PGS; do kill -TERM -- -$g 2>/dev/null; done; sleep 15; for g in $PGS; do kill -KILL -- -$g 2>/dev/null; done; }
carla_here() { pgrep -af "CarlaUE4" | grep -v pgrep | grep -qE "graphicsadapter=$GPU( |$)"; }
free_gb() { echo $(( $(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )); }
gpu_state() {  # 다른 작업 포함 GPU 상태 한 줄(동시 실행 기록용)
  local u n used util
  u=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader)
  n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  used=$(nvidia-smi -i $GPU --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1)
  echo "GPU$GPU 연산 프로세스 $n, 사용 MiB·이용률 % = $used"
}
guard() {
  [ -f $O/STOP ] && { log "STOP 파일 → 중지"; kill_all; echo GGS_STOPPED >> $O/run.log; exit 3; }
  carla_here && { log "GPU$GPU 에 CarlaUE4 → 중지(NAVSIM 학습 GPU 에서 CARLA 금지)"; kill_all; echo GGS_CARLA >> $O/run.log; exit 4; }
  return 0
}
# ---------------------------------------------------------------- 대기
ok=0; t0=$(date +%s)
log "=== GGS 관문 대기 시작(GPU$GPU, 필요 ${NEED_GB} GB, CarlaUE4 없음, 60 초 간격 연속 3 회) ==="
while [ $ok -lt 3 ]; do
  [ -f $O/STOP ] && { log "STOP(대기 중)"; exit 3; }
  [ $(( $(date +%s) - t0 )) -gt $((MAX_WAIT_H * 3600)) ] && { log "최대 대기 ${MAX_WAIT_H} h 초과 → 끝(시작 안 함)"; echo GGS_WAIT_TIMEOUT >> $O/run.log; exit 5; }
  f=$(free_gb)
  if carla_here || [ "$f" -lt "$NEED_GB" ]; then
    [ $ok -gt 0 ] || [ $(( ($(date +%s) - t0) % 600 )) -lt 60 ] && log "대기: 여유 ${f} GB(필요 ${NEED_GB}), CARLA $(carla_here && echo 있음 || echo 없음); $(gpu_state)"
    ok=0
  else ok=$((ok + 1)); log "확인 $ok/3: 여유 ${f} GB, CARLA 없음; $(gpu_state)"; fi
  [ $ok -lt 3 ] && sleep 60
done
log "=== GPU$GPU 시작(다른 작업과 동시 실행 가능) — $(gpu_state) ==="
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
train_cmd() {  # 신호 종료(rc ≥ 128)만 latest.pth 에서 최대 2 회 재개(G1·T2 와 같은 규칙), 수치 문제는 재개 안 함
  local cfg=$1 wd=$2 s=$3; shift 3
  echo "mkdir -p $wd; try=0; while :; do a=(--no-validate --work-dir $wd --seed $s --cfg-options data.workers_per_gpu=6 $*); \
[ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth); $PY tools/train.py $cfg \"\${a[@]}\" > $wd/train_try\$try.log 2>&1; rc=\$?; \
[ \$rc = 0 ] && exit 0; grep -qiE 'FloatingPointError|non-finite|nan or inf|비유한|동결 검사 실패|FreezeParamsHook:' $wd/train_try\$try.log && exit \$rc; \
[ \$rc -ge 128 ] && [ \$try -lt 2 ] || exit \$rc; try=\$((try+1)); sleep 60; done"
}
DUMP="env HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/epdms92/dump_chain_windows_map.py"
# ---------------------------------------------------------------- 0) CPU 시험 + 1) 스모크
if [ ! -f $O/.smoke_ok ]; then
  for t in tools/verify_ggs/test_ggs_cpu.py tools/verify_ggs/test_ggs_decoder_cpu.py tools/verify_ggs/test_gate_ggs_cpu.py tools/verify_ggs/check_cfgs_ggs_cpu.py; do
    guard
    n=$(basename $t .py)
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY $t > $O/cpu_$n.log 2>&1 || { log "CPU 시험 실패 $t($O/cpu_$n.log)"; echo GGS_CPU_FAILED >> $O/run.log; exit 1; }
  done
  log "CPU 시험 4 종 통과"
  S=$O/smoke; CKM=$MFR/runs/mf_s0/iter_${IT}_ema.pth
  J=("smk_dump_mf|$S/d_mf/DONE|$DUMP $MFD/test_mf.py $CKM --chains $CH --out $S/d_mf --start $START --count 20 --workers 1 --max-gpu-gb 4")
  for a in $ARMS; do J+=("smk_dump_$a|$S/d_$a/DONE|$DUMP $D/test_$a.py $CKM --chains $CH --out $S/d_$a --start $START --count 20 --workers 1 --max-gpu-gb 4"); done
  run_jobs 4 "${J[@]}" || { log "스모크 덤프 실패"; echo GGS_SMOKE_FAILED >> $O/run.log; exit 1; }
  J=("smk_tr_mf|$S/tr_mf/iter_12.pth|$(train_cmd $MFD/ft_mf_s0.py $S/tr_mf 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)")
  for a in $ARMS; do J+=("smk_tr_$a|$S/tr_$a/iter_12.pth|$(train_cmd $D/ft_${a}_s0.py $S/tr_$a 0 runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=1)"); done
  log "스모크 학습 시작 전: $(gpu_state)"
  run_jobs 4 "${J[@]}" || { log "스모크 학습 실패"; echo GGS_SMOKE_FAILED >> $O/run.log; exit 1; }
  log "스모크 학습 끝: $(gpu_state)"
  $PY - $S $MFR/dump/mf_s0 <<'PYEOF' 2>&1 | tee -a $O/run.log; [ ${PIPESTATUS[0]} = 0 ] || { log "스모크 판정 실패"; echo GGS_SMOKE_FAILED >> $O/run.log; exit 1; }
import sys, json, glob, math, numpy as np
S, ref = sys.argv[1], sys.argv[2]
keys = ["tokens", "modes16", "poses16", "raw16", "resc16", "feat16", "veto16", "sel"]
a = np.load(f"{S}/d_mf/modes.npz")
assert len(a["tokens"]) == 20
r = np.load(f"{ref}/modes.npz")
bad = [k for k in keys if not np.array_equal(a[k], r[k][:20])]
assert not bad, f"mf 20 창 ≠ 저장된 G1 mf_s0 덤프 앞 20 창(none 재사용 근거 깨짐): {bad}"
print("[스모크] mf 20 창 = 저장된 G1 mf_s0 덤프 앞 20 창(비트 동일)")
for arm in ("G", "Gshuf", "Goff"):
    b = np.load(f"{S}/d_{arm}/modes.npz")
    bad = [k for k in keys if not np.array_equal(a[k], b[k])]
    assert not bad, f"{arm}: 게이트 0 덤프가 mf 와 다름 {bad}"
    print(f"[스모크] {arm} 게이트 0 덤프 20 창 = mf 비트 동일({keys})")
def stat(arm):
    js = sorted(glob.glob(f"{S}/tr_{arm}/*.log.json"))[-1]
    rec = [json.loads(l) for l in open(js) if '"mode": "train"' in l]
    assert len(rec) >= 12, (arm, len(rec))
    for x in rec:
        for k, v in x.items():
            if ("loss" in k or k.startswith("plan_ggs") or k.startswith("plan_meanflow")) and isinstance(v, float):
                assert math.isfinite(v), (arm, k, v)
    need = ["plan_loss_meanflow"] + (["plan_loss_ggs_rec", "plan_ggs_gate", "plan_ggs_n_valid"] if arm != "mf" else [])
    for k in need:
        assert all(k in x for x in rec), (arm, k)
    t = float(np.mean([x["time"] for x in rec[2:12]]))
    return rec, max(x["memory"] for x in rec), t
rm, mm, tm = stat("mf")
print(f"[스모크] mf 기준: 최대 메모리 {mm} MiB, 반복 {tm:.3f} s (iter 3–12 평균, 동시 실행 4 개 조건)")
out = dict(mf=dict(mem=mm, time=tm))
over = []
for arm in ("G", "Gshuf", "Goff"):
    rec, m, t = stat(arm)
    out[arm] = dict(mem=m, time=t, rec_loss_last=rec[-1]["plan_loss_ggs_rec"], n_valid=rec[-1]["plan_ggs_n_valid"])
    print(f"[스모크] {arm}: 최대 메모리 {m} MiB({m / mm - 1:+.1%}), 반복 {t:.3f} s({t / tm - 1:+.1%}), L_rec {rec[0]['plan_loss_ggs_rec']:.4f}→{rec[-1]['plan_loss_ggs_rec']:.4f}, "
          f"유효 Gaussian {rec[-1]['plan_ggs_n_valid']:.1f}, |g| {rec[-1]['plan_ggs_gate']:.2e}")
    if m > 1.10 * mm or t > 1.10 * tm:
        over.append(arm)
json.dump(out, open(f"{S}/smoke_cost.json", "w"), indent=1)
assert not over, f"mf 대비 +10 % 초과(메모리 또는 반복 시간): {over} → 멈춤(원인 수정 뒤 다시)"
PYEOF
  touch $O/.smoke_ok
fi
# ---------------------------------------------------------------- 2) 본 학습 9 개(동시 실행 수 = 실측 메모리 기반)
PEAK_MIB=$($PY -c "import json; d=json.load(open('$O/smoke/smoke_cost.json')); print(max(v['mem'] for v in d.values()))")
PER_GB=$($PY -c "print(int(-(-($PEAK_MIB * 1.3 / 1024 + 1.5) // 1)))")
F=$(free_gb)
SLOTS=$(( (F - MARGIN_GB) / PER_GB )); [ $SLOTS -gt 6 ] && SLOTS=6
log "본 학습: 스모크 최대 할당 ${PEAK_MIB} MiB → 작업당 ${PER_GB} GB 가정, 여유 ${F} GB − ${MARGIN_GB} → 동시 ${SLOTS}; $(gpu_state)"
[ $SLOTS -ge 1 ] || { log "동시 실행 수 0(여유 부족) → 멈춤(대기기를 다시 기동하면 이어 함)"; echo GGS_NO_ROOM >> $O/run.log; exit 6; }
J=()
for s in 0 1 2; do for a in $ARMS; do
  wd=$O/runs/${a}_s$s
  J+=("train_${a}_s$s|$wd/iter_$IT.pth|$(train_cmd $D/ft_${a}_s$s.py $wd $s)")
done; done
run_jobs $SLOTS "${J[@]}" || { echo GGS_TRAIN_FAILED >> $O/run.log; exit 1; }
$PY - $O <<'PYEOF' 2>&1 | tee -a $O/run.log
import sys, json, glob, numpy as np
O = sys.argv[1]
for d in sorted(glob.glob(f"{O}/runs/*_s*")):
    js = sorted(glob.glob(f"{d}/*.log.json"))
    rec = [json.loads(l) for f in js for l in open(f) if '"mode": "train"' in l]
    if rec:
        print(f"[학습 실측] {d.split('/')[-1]}: 최대 메모리 {max(x['memory'] for x in rec)} MiB, 반복 평균 {np.mean([x['time'] for x in rec]):.3f} s, "
              f"L_rec 끝 {rec[-1].get('plan_loss_ggs_rec', float('nan')):.4f}, |g| 끝 {rec[-1].get('plan_ggs_gate', float('nan')):.2e}")
PYEOF
# ---------------------------------------------------------------- 3) EMA 변환
for s in 0 1 2; do for a in $ARMS; do
  guard
  wd=$O/runs/${a}_s$s
  [ -f $wd/iter_${IT}_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd $IT --config $D/ft_${a}_s$s.py >> $O/ema.log 2>&1 \
    || { log "EMA 변환 실패 $wd"; echo GGS_EMA_FAILED >> $O/run.log; exit 1; }
done; done
log "학습·EMA 변환 끝"
# ---------------------------------------------------------------- 4) 덤프(결정적, G1 과 같은 창)
J=()
for s in 0 1 2; do for a in $ARMS; do
  J+=("dump_${a}_s$s|$O/dump/${a}_s$s/DONE|$DUMP $D/test_$a.py $O/runs/${a}_s$s/iter_${IT}_ema.pth --chains $CH --out $O/dump/${a}_s$s --start $START --count $COUNT --workers 4 --max-gpu-gb 4")
done; done
DSLOTS=$SLOTS; [ $DSLOTS -lt 3 ] && DSLOTS=3
run_jobs $DSLOTS "${J[@]}" || { echo GGS_DUMP_FAILED >> $O/run.log; exit 1; }
log "덤프 끝 — GPU$GPU 사용 끝; $(gpu_state)"
# ---------------------------------------------------------------- 5) CPU 채점
J=()
for s in 0 1 2; do for a in $ARMS; do
  dd=$O/dump/${a}_s$s
  J+=("score_${a}_s$s|$dd/score/scores.npz|source scripts/navsim/navsim_env.sh >/dev/null 2>&1; CUDA_VISIBLE_DEVICES='' \$NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes $dd/modes.npz --out $dd/score --workers 6")
done; done
run_jobs 3 "${J[@]}" || { echo GGS_SCORE_FAILED >> $O/run.log; exit 1; }
# ---------------------------------------------------------------- 6) 판정(§4.1 사전 등록, none = G1 mf 재사용)
( source scripts/navsim/navsim_env.sh >/dev/null 2>&1; CUDA_VISIBLE_DEVICES="" $NAVSIM_PY tools/navsim/ggs/gate_ggs.py --root $O --none-root $MFR --out $O/decision.json \
    --gt-pkl data/infos/navsim_20261019/navsim_navtrain.pkl ) 2>&1 | tee -a $O/run.log; [ ${PIPESTATUS[0]} = 0 ] || { log "판정 실패"; echo GGS_GATE_FAILED >> $O/run.log; exit 1; }
echo GGS_GATE_DONE >> $O/run.log
log "=== GGS-G1 끝 — $O/decision.json. 다음 단계(G2 등)는 사용자 승인 뒤 ==="
