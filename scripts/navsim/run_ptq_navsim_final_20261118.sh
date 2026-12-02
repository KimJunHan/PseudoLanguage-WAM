#!/bin/bash
# 수정(2026-11-18): NAVSIM 최종 모델(safe-reward GRPO final_ema 시드 0/1[/2] + 시드별 안전 판정 필터) 학습 후 양자화(PTQ) 정확도 표 — 새 파일.
#   기존 scripts/navsim/run_ptq_navsim_20261109.sh(무수정)와 다른 점(상세 docs/navsim_ptq_final_20261118.md §3):
#   ① 추론 = tools/quant/ptq_navsim_final_20261118.py: 결정적 DAF(HIPAD_DAF_DETERMINISTIC=1)·cudnn_benchmark=False(최종 체인 평가 규약),
#      한 번의 순전파로 navsim_pred.pkl + 필터 입력 modes.npz(양자화 모델 특징). ② 필터 = tools/navsim/safety_scorer/apply_split.py(무수정),
#      헤드·규칙은 시드별 학습된 것 그대로(규칙 A τ0.2 δ0.1). ③ 원 정밀도 기준 = 체인 결과 evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard][_safetyfilter]
#      (다시 돌리지 않음 — 같은 경로를 dump_eval_split 이 전 token 비트 재현했다). ④ 잡음 바닥 행 nondet = 비결정 경로(결정적 DAF 끔 + cudnn_benchmark=True).
#   ⑤ GPU0(HIPAD_ALLOW_GPU0=1)·GPU1(PTQ_ALLOW_GPU=1) 공유, 레인당 한 번에 한 작업, 시작 전 여유 VRAM ≥ 40 GiB 대기. GPU2·GPU3 금지.
#   ⑥ CPU: OMP/MKL 4, 데이터 워커 6, EPDMS 채점 스레드 6, 채점은 CPU 잠금으로 한 번에 하나.
#   레인(GPU 하나에 시드 목록, 순서대로):  LANE_GPU=0 LANE_SEEDS="0"   /   LANE_GPU=1 LANE_SEEDS="1"
#   시드 2 는 LANE_SEEDS 에 넣으면 그 차례에 final_ema·헤드·체인 기준 평가가 모두 있을 때만 하고, 없으면 기록 후 건너뛴다(기다리지 않음).
#   행(ROWS, 기본 int8_bb,nondet_a,nondet_b,fp8_bb,int8_bbdec): 이름|quant|scope|비결정
#   navhard 행(NAVHARD_ROWS, 기본 navtest 와 같은 5 행): navtest 같은 행의 calib_amax.json 으로 같은 양자화 모델(원 정밀도 행은 보정 없음).
#   int8_bb = 배포 구성(백본+FPN INT8, 디코더는 평가·11-17 지연 측정 경로와 같은 fp32 — 디코더 안 flash attention 핵심만 내부 bf16).
#   스모크: SMOKE=N → navtest·navhard 앞 N 장면, 보정 창 CALIB_WINDOWS(스모크 기본 8), 탐침 PROBE_WINDOWS(스모크 기본 8), 출력 $OUTROOT/smoke/.
#     스모크에는 행 fp_det(원 정밀도 결정적)도 넣어 체인 기준과 비트 일치를 확인한다(--require-chain-identical).
#   사용(본 실행 — 검토 2 회 뒤):
#     cd /home1/irteam/data-vol1/src/HiP-AD_refactor && mkdir -p results/navsim_ptq_final_20261118
#     LANE_GPU=0 LANE_SEEDS="0" setsid nohup bash scripts/navsim/run_ptq_navsim_final_20261118.sh > results/navsim_ptq_final_20261118/lane_g0.log 2>&1 < /dev/null &
#     LANE_GPU=1 LANE_SEEDS="1" setsid nohup bash scripts/navsim/run_ptq_navsim_final_20261118.sh > results/navsim_ptq_final_20261118/lane_g1.log 2>&1 < /dev/null &
#     요약(두 레인 끝난 뒤, CPU): python tools/quant/ptq_navsim_final_summary_20261118.py --root results/navsim_ptq_final_20261118 --seeds 0 1
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=.
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
G=${LANE_GPU:?LANE_GPU(0|1)}; SEEDS=${LANE_SEEDS:?LANE_SEEDS}
case "$G" in 0) GPUENV=(HIPAD_ALLOW_GPU0=1);; 1) GPUENV=(PTQ_ALLOW_GPU=1);; *) echo "LANE_GPU=$G — 0 또는 1 만(GPU2·3 금지)"; exit 1;; esac
SMOKE=${SMOKE:-0}
OUTROOT=results/navsim_ptq_final_20261118
if [ "$SMOKE" -gt 0 ]; then
  BASE=$OUTROOT/smoke; CALIB_WINDOWS=${CALIB_WINDOWS:-8}; PROBE_WINDOWS=${PROBE_WINDOWS:-8}
  ROWS=${ROWS:-fp_det,int8_bb,nondet_a,nondet_b,fp8_bb,int8_bbdec}; NAVHARD_ROWS=${NAVHARD_ROWS:-fp_det,int8_bb,nondet_a,fp8_bb,int8_bbdec}
else
  BASE=$OUTROOT; CALIB_WINDOWS=${CALIB_WINDOWS:-64}; PROBE_WINDOWS=${PROBE_WINDOWS:-3000}
  # 수정(2026-11-18, 조정자 결정 1·4): nondet 2 회, navhard 도 전 행 #이전 ROWS=int8_bb,nondet,fp8_bb,int8_bbdec NAVHARD_ROWS=int8_bb,nondet
  ROWS=${ROWS:-int8_bb,nondet_a,nondet_b,fp8_bb,int8_bbdec}; NAVHARD_ROWS=${NAVHARD_ROWS:-int8_bb,nondet_a,nondet_b,fp8_bb,int8_bbdec}
fi
MIN_FREE_GB=${MIN_FREE_GB:-40}
TCFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
EV=evaluation/grpo_navsim_safe_20261116
NAVTEST_INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
NAVHARD_INFOS=data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl
CPU_LOCK=$OUTROOT/.cpu_score.lock
GPU0_LOCK=/tmp/claude-500/gpu0_timing.lock     # 11-09 도구와 같은 GPU0 잠금(연산시간 측정과 겹치지 않게)
mkdir -p "$BASE"
L=$BASE/lane_g$G.chain.log
log() { echo "[$(date '+%F %T')] [g$G] $*" | tee -a "$L"; }
die() { log "[중단] $*"; echo "PTQ_FINAL_LANE_FAILED g$G" >> "$L"; exit 1; }
# 수정(2026-11-18, 검토 B): 같은 차선을 두 번 띄우면 s<seed> 폴더에서 경합 → 차선별 잠금(자식에는 fd 9 를 닫는다)
exec 9>"$OUTROOT/.lane_g$G.lock"
flock -n 9 || { echo "[g$G] 같은 차선이 이미 실행 중"; exit 1; }

row_spec() {  # 이름 → "quant scope nondet"
  case $1 in
    # 수정(2026-11-18, 조정자 결정 1): 잡음 바닥 비결정 행을 시드마다 2 회(nondet_a, nondet_b) #이전 nondet) echo "none bb 1"
    fp_det) echo "none bb 0";; nondet_a|nondet_b) echo "none bb 1";; int8_bb) echo "int8 bb 0";;
    int8_bbdec) echo "int8 bb_dec 0";; fp8_bb) echo "fp8 bb 0";; *) return 1;;
  esac
}
heads_of() { case $1 in 0) echo results/navsim_safety_scorer_safe_20261117;; 1) echo results/navsim_safety_scorer_safe_s1_20261117;;
                        2) echo results/navsim_safety_scorer_safe_s2_20261118;; esac; }

wait_vram() {
  local free
  while : ; do
    free=$(nvidia-smi -i "$G" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge $((MIN_FREE_GB * 1024)) ] && { log "GPU$G 여유 ${free} MiB ≥ ${MIN_FREE_GB} GiB → 시작: $1"; return 0; }
    log "GPU$G 여유 ${free} MiB < ${MIN_FREE_GB} GiB → 10 분 뒤 다시: $1"; sleep 600
  done
}
gpu_run() {  # $1 설명, $2 로그, 나머지 = 명령(환경은 앞에서). GPU0 은 잠금.
  local what=$1 lg=$2; shift 2
  wait_vram "$what"
  if [ "$G" = 0 ]; then
    ( exec 8>"$GPU0_LOCK"; flock 8; env CUDA_VISIBLE_DEVICES=$G "${GPUENV[@]}" "$@" ) > "$lg" 2>&1
  else
    env CUDA_VISIBLE_DEVICES=$G "${GPUENV[@]}" "$@" > "$lg" 2>&1
  fi
}

score_split() {  # $1 pred $2 out_dir $3 navtest|navhard $4 subset info(스모크) — CPU, 잠금으로 한 번에 하나
  local pred=$1 out=$2 sp=$3 sub=${4:-}
  ( exec 8>&- ; exec 7>"$CPU_LOCK"; flock 7
    source scripts/navsim/navsim_env.sh
    export THREADS=6
    if [ "$sp" = navtest ]; then
      if [ -n "$sub" ]; then
        # navsim_epdms_subset.sh 는 워커 8 고정이라 같은 명령을 스레드 6 으로 직접(그 파일과 같은 인자)
        TOK=$("$NAVSIM_PY" -I -c "import pickle,sys;print(','.join(pickle.load(open(sys.argv[1],'rb'))['metadata']['eval_tokens']))" "$sub")
        mkdir -p "$out"
        PYTHONPATH=tools/navsim "$NAVSIM_PY" "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage.py" \
          "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$PWD/tools/navsim/navsim_hydra]" \
          train_test_split=navtest "train_test_split.scene_filter.tokens=[$TOK]" agent=navsim_laq_agent \
          "agent.pred_path=$(realpath "$pred")" experiment_name=navsim_laq_ptq_subset "metric_cache_path=$NAVSIM_METRIC_CACHE" \
          "output_dir=$(realpath "$out")" worker.threads_per_node=6 > "$out/navsim_eval.log" 2>&1 || exit 1
        "$NAVSIM_PY" tools/navsim/navsim_check_pdm_csv.py --csv "$(ls -t "$out"/*.csv | head -1)" --expected-tokens "$sub" > "$out/epdms.txt" || exit 1
      else
        bash tools/navsim/run_navsim_eval_cpu8.sh "$pred" "$out" "$NAVTEST_INFOS" > "$out.score.log" 2>&1 || exit 1
      fi
    else
      [ -n "$sub" ] && { echo "navhard 부분집합 채점 미지원(스모크는 추론·필터 경로만)"; exit 0; }
      bash scripts/navsim/run_navhard_eval_cpu8.sh "$pred" "$out" "$NAVHARD_INFOS" > "$out.score.log" 2>&1 || exit 1
    fi )
}

post_row() {  # 백그라운드: 필터 적용 → 필터 없음·있음 채점. $1 행 폴더 $2 seed $3 split
  local d=$1 s=$2 sp=$3 H; H=$(heads_of "$s")
  local sub=""; [ "$SMOKE" -gt 0 ] && sub=$(ls "$d"/first*.pkl)
  local part=(); [ "$SMOKE" -gt 0 ] && part=(--allow-partial)
  ( exec 8>&-
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY tools/navsim/safety_scorer/apply_split.py --modes-dir "$d" --ref-pred "$(realpath "$d/navsim_pred.pkl")" \
        --heads "$H/heads_x/heads.pt" --rule-json "$H/rule_chosen.json" --out-dir "${d}_safetyfilter" "${part[@]}" > "${d}_safetyfilter.apply.log" 2>&1 \
      || { echo FAIL > "$d/POST_FAIL"; exit 1; }
    score_split "$d/navsim_pred.pkl" "$d/epdms" "$sp" "$sub" || { echo FAIL > "$d/POST_FAIL"; exit 1; }
    score_split "${d}_safetyfilter/navsim_pred.pkl" "${d}_safetyfilter/epdms" "$sp" "$sub" || { echo FAIL > "$d/POST_FAIL"; exit 1; }
    touch "$d/POST_DONE" ) &
  PIDS+=($!)
  log "필터·채점 시작(백그라운드 PID $!): $d"
}

probe_seed() {  # $1 seed → $2 폴더. 11-09 규칙(ptq_navsim.py MODE probe 와 같은 두 실행). 결과 = 탐침 json 두 개
  local s=$1 pd=$2 ck=$3
  [ -f "$pd/a_none/probe_none_bb.json" ] && [ -f "$pd/b_int8_bbdec/probe_int8_bb_dec.json" ] && return 0
  [ -e "$pd" ] && die "탐침 폴더가 불완전하게 있다: $pd (손으로 확인)"
  local P=(env HIPAD_DAF_DETERMINISTIC=1 $PY tools/quant/ptq_navsim.py "$TCFG" "$ck" --max-gpu-gb 30 --calib-windows "$CALIB_WINDOWS"
           --precision mixed --probe-ego-windows "$PROBE_WINDOWS" --cfg-options cudnn_benchmark=False data.workers_per_gpu=6)
  gpu_run "탐침 a s$s" "$pd.a.log" "${P[@]}" --out-dir "$pd/a_none" --quant none || die "탐침 a 실패 s$s ($pd.a.log)"
  gpu_run "탐침 b s$s" "$pd.b.log" "${P[@]}" --out-dir "$pd/b_int8_bbdec" --quant int8 --scope bb_dec || die "탐침 b 실패 s$s ($pd.b.log)"
}
ego_args() {  # $1 탐침 폴더 → 11-09 규칙: 비0 사례가 있으면 --ego-amax-json, 없으면 --exclude-ego-out
  local PA=$1/a_none/probe_none_bb.json PB=$1/b_int8_bbdec/probe_int8_bb_dec.json nz
  nz=$($PY - "$PA" "$PB" <<'PYEOF'
import sys, json
n = 0
for p in sys.argv[1:]:
    d = json.load(open(p)); n += sum(v["nonzero_frames"] for v in d["summary"].values())
    n += sum(v["n"] for v in d.get("probe_quant_nonzero_pass", {}).values())
print(n)
PYEOF
)
  if [ "$nz" -gt 0 ]; then echo "--ego-amax-json $PA $PB"; else echo "--exclude-ego-out"; fi
}

PIDS=()
log "=== 레인 시작 GPU$G 시드[$SEEDS] 행[$ROWS] navhard[$NAVHARD_ROWS] SMOKE=$SMOKE 보정 창 $CALIB_WINDOWS 탐침 창 $PROBE_WINDOWS"
for s in $SEEDS; do
  CK=results/grpo_navsim_safe_20261116/runs/full_s$s/final_ema.pth
  H=$(heads_of "$s"); REF=$EV/full_s$s; REFH=$EV/full_s${s}_navhard
  miss=""
  for f in "$CK" "$H/heads_x/heads.pt" "$H/rule_chosen.json" "$REF/navsim_pred.pkl" "$REFH/navsim_pred.pkl" "$REFH/navhard_test_cfg.py" \
           "$EV/full_s${s}_safetyfilter/epdms" "$EV/full_s${s}_navhard_safetyfilter/epdms"; do [ -e "$f" ] || miss="$miss $f"; done
  [ "$s" = 2 ] && [ ! -f results/grpo_navsim_safe_20261116/runs/full_s2/DONE ] && miss="$miss full_s2/DONE"
  if [ -n "$miss" ]; then
    [ "$s" = 2 ] && { log "시드 2 준비 안 됨(건너뜀, 기다리지 않음):$miss"; continue; }
    die "시드 $s 준비물 없음:$miss"
  fi
  SD=$BASE/s$s; mkdir -p "$SD"
  LIM=(); [ "$SMOKE" -gt 0 ] && LIM=(--limit-scenes "$SMOKE")
  T=(--workers 6 --max-gpu-gb 30 --min-free-gb "$MIN_FREE_GB" --calib-windows "$CALIB_WINDOWS" "${LIM[@]}")
  for sp in navtest navhard; do
    if [ $sp = navtest ]; then R=$ROWS; CFG=$TCFG; CREF=$REF/navsim_pred.pkl; else R=$NAVHARD_ROWS; CFG=$REFH/navhard_test_cfg.py; CREF=$REFH/navsim_pred.pkl; fi
    for row in ${R//,/ }; do
      spec=$(row_spec "$row") || die "모르는 행 $row"; read -r q sc nd <<< "$spec"
      d=$SD/${sp}_$row
      if [ -f "$d/DONE" ]; then log "이미 있음(건너뜀 아님 — 재사용): $d"; [ -f "$d/POST_DONE" ] || post_row "$d" "$s" "$sp"; continue; fi
      [ -e "$d" ] && die "출력 폴더가 불완전하게 있다: $d (손으로 확인·정리 후 재시작)"
      X=(--quant "$q" --scope "$sc" --chain-ref "$CREF")
      [ "$row" = fp_det ] && X+=(--require-chain-identical)
      if [ "$q" != none ]; then
        if [ $sp = navhard ]; then
          [ -f "$SD/navtest_$row/calib_amax.json" ] || die "navhard $row 은 navtest 같은 행(calib_amax.json)이 먼저 필요"
          X+=(--calib-from "$SD/navtest_$row")
        else
          X+=(--calib-cfg "$TCFG")
          if [ "$sc" = bb_dec ]; then probe_seed "$s" "$SD/ego_probe" "$CK"; read -ra EA <<< "$(ego_args "$SD/ego_probe")"; X+=("${EA[@]}"); log "ego DAF 규칙 s$s: ${EA[*]}"; fi
        fi
      fi
      if [ "$nd" = 1 ]; then DETENV=(env -u HIPAD_DAF_DETERMINISTIC); X+=(--nondet); else DETENV=(env HIPAD_DAF_DETERMINISTIC=1); fi
      log "=== s$s $sp $row: quant=$q scope=$sc 비결정=$nd"
      gpu_run "s$s $sp $row" "$d.infer.log" "${DETENV[@]}" $PY tools/quant/ptq_navsim_final_20261118.py "$CFG" "$CK" --out-dir "$d" "${T[@]}" "${X[@]}" \
        || die "추론 실패 s$s $sp $row ($d.infer.log)"
      [ -f "$d/DONE" ] || die "DONE 없음: $d"
      grep "체인 기준 대비" "$d.infer.log" | tail -1 | while read -r l; do log "$l"; done
      post_row "$d" "$s" "$sp"
    done
  done
done
log "필터·채점 대기: ${PIDS[*]:-없음}"
fail=0; for p in "${PIDS[@]}"; do wait "$p" || fail=1; done
[ $fail = 0 ] || die "필터·채점 실패 — $BASE/s*/*/POST_FAIL 확인"
log "=== 레인 완료 GPU$G"; echo "PTQ_FINAL_LANE_DONE g$G" >> "$L"
