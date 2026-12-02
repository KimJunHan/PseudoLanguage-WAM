#!/bin/bash
# 수정(2026-11-09): 사용자 결정 "6단계 양자화: PTQ(학습 후 양자화) 정확도 표 먼저, 저하가 잡음 바닥을 넘을 때만 QAD".
#   설계 docs/stage5_6_feasibility_20261106.md §B.5, 도구 tools/quant/ptq_fakequant.py(가짜 양자화 = 정확도 시뮬레이션, 지연 이득 주장 안 함).
#   모델: nuScenes 2단계 최종 EMA results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim/iter_35160_ema.pth,
#   config configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py(rescore 수정 후 소스).
#   행(ROW 이름|정밀도|양자화|범위):
#     fp32_a     fp32(fp16 끔)              — 기준
#     fp32_b     fp32 재실행                 — 잡음 바닥(DAF atomicAdd 비결정성)
#     int8_bb    fp32 + 백본·FPN W8(채널별)A8(텐서별) INT8
#     fp8_bb     fp32 + 백본·FPN FP8 e4m3 W·A
#     int8_bbdec fp32 + 백본·FPN·디코더 Linear INT8 (교사 융합 QwenTokenAttn 제외, DAF 연산 자체 fp32)
#     학습 정밀도(mixed: 백본 fp16 auto_fp16, FPN bf16 = config 그대로)는 기존 결과 재사용 — 지각 = evaluation/..._ema(11-05),
#     계획 = evaluation/..._ema_rescorefix(11-06). 같은 rescorefix results.pkl 의 지각 지표도 CPU 로 다시 채점해(mixed_rescorefix) 두 번째 표본으로 둔다.
#   보정: nuScenes train 무작위 장면 32 × 연속 8 프레임 = 256 표본(seed 0), val 사용 금지(도구가 token 겹침 검사).
#   출력: 새 폴더 evaluation/ptq_nusc_20261109/<ROW>/ (SMOKE=1 이면 evaluation/ptq_nusc_20261109_smoke50/, val 앞 50 표본, 지표 대신 출력 비교).
#   GPU: GPU0(공용), HIPAD_ALLOW_GPU0=1, GPU 추론 구간 동안 /tmp/claude-500/gpu0_timing.lock 을 잡는다. 채점(CPU)은 GPU 를 보이지 않게
#     (CUDA_VISIBLE_DEVICES="") 백그라운드로 돌려 다음 행 추론과 겹친다. 실패하면 멈춘다(건너뛰지 않음).
#   사용:
#     source /home1/irteam/data-vol1/hipad_env.sh
#     SMOKE=1 bash scripts/nuscenes/run_ptq_20261109.sh                       # 경로 검증(약 10 분)
#     setsid nohup bash scripts/nuscenes/run_ptq_20261109.sh > results/ptq_nusc_20261109.log 2>&1 < /dev/null &
#     echo $! > results/.ptq_nusc_20261109.pid   # 중지는 PID 로만: kill -- -$(cat results/.ptq_nusc_20261109.pid)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
export CUDA_VISIBLE_DEVICES=0
export HIPAD_ALLOW_GPU0=1
check_gpu 0
SMOKE=${SMOKE:-0}
ONLY=${ONLY:-}          # 쉼표 목록이면 그 행만
CFG=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
CKPT=results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim/iter_35160_ema.pth
OLD=evaluation/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ema
RSF=evaluation/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ema_rescorefix
GPU0_LOCK=/tmp/claude-500/gpu0_timing.lock
if [ "$SMOKE" = 1 ]; then BASE=evaluation/ptq_nusc_20261109_smoke50; LIMIT=50; else BASE=evaluation/ptq_nusc_20261109; LIMIT=0; fi
# 수정(2026-11-09): MODE — main(기본, 처음 실행) | rescore(ONLY 행의 기존 results.pkl 을 다시 채점: 잠금 fd 결함으로 끊은 채점 재시작)
#   | probe(ego DAF train 탐침 2 종, docs/ptq_nuscenes_20261109.md §2) | bbdec(규칙 적용 int8_bbdec 재실행 + 전체 요약).
MODE=${MODE:-main}
EGO_ARGS=()
ROWS=(
  "fp32_a|fp32|none|bb"
  "fp32_b|fp32|none|bb"
  "int8_bb|fp32|int8|bb"
  "fp8_bb|fp32|fp8|bb"
  "int8_bbdec|fp32|int8|bb_dec"
)
[ "$SMOKE" = 1 ] && ROWS+=("mixed_tool|mixed|none|bb")   # 경로 검증: 도구의 mixed 출력이 기존 rescorefix 와 잡음 수준으로 같은지
[ -f "$CFG" ] && [ -f "$CKPT" ] || die "config/체크포인트 없음"
[ -f "$RSF/results.pkl" ] && [ -f "$RSF/planning_nusc.json" ] && [ -f "$OLD/metrics_summary.json" ] || die "기존 평가 없음"
sel() { [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1,"* ]]; }
score_bg() {  # $1 출력 폴더 — CPU 채점(지각 전체 + 계획)
  local out=$1
  # 수정(2026-11-09): 결함 수정 — 백그라운드 채점 subshell 이 GPU0 잠금 fd 8 을 물려받아 채점이 끝날 때까지(~75 분) 잠금이 풀리지 않았다
  #   (int8_bbdec 중단 뒤에도 잠금 유지). subshell 첫 줄에서 fd 8 을 닫는다.
  ( exec 8>&-
    export CUDA_VISIBLE_DEVICES=""
    $PY tools/eval_from_pkl.py "$CFG" "$out/results.pkl" --eval bbox --cfg-options evaluation.jsonfile_prefix="$out" \
        > "$out/eval_$(date +%m%d_%H%M).log" 2>&1 || { echo "FAIL eval_from_pkl $out" > "$out/SCORE_FAIL"; exit 1; }
    $PY tools/eval_nusc_planning.py "$CFG" "$out/results.pkl" --out "$out/planning_nusc.json" > "$out/planning.log" 2>&1 \
        || { echo "FAIL planning $out" > "$out/SCORE_FAIL"; exit 1; }
    touch "$out/SCORE_DONE" ) &
  echo $! > "$out/.score.pid"
  log "채점 시작(백그라운드 PID $(cat "$out/.score.pid")): $out"
}

PROBE_DIR=$BASE/ego_probe
if [ "$MODE" = probe ]; then
  [ -e "$PROBE_DIR" ] && die "탐침 폴더가 이미 있다: $PROBE_DIR"
  mkdir -p "$PROBE_DIR"
  exec 8>"$GPU0_LOCK"; log "GPU0 잠금 대기"; flock 8 || die "잠금 실패"; log "GPU0 잠금 획득(탐침)"
  $PY tools/quant/ptq_fakequant.py "$CFG" "$CKPT" --out "$PROBE_DIR/probe_fp32.json" --precision fp32 --probe-ego-scenes 300 --probe-seed 1 \
      > "$PROBE_DIR/probe_fp32.log" 2>&1 &
  pa=$!
  $PY tools/quant/ptq_fakequant.py "$CFG" "$CKPT" --out "$PROBE_DIR/probe_int8_bbdec.json" --precision fp32 --quant int8 --scope bb_dec \
      --probe-ego-scenes 300 --probe-seed 1 > "$PROBE_DIR/probe_int8_bbdec.log" 2>&1 &
  pb=$!
  wait $pa || die "fp32 탐침 실패($PROBE_DIR/probe_fp32.log)"; wait $pb || die "int8 탐침 실패($PROBE_DIR/probe_int8_bbdec.log)"
  exec 8>&-; log "=== 탐침 완료 → $PROBE_DIR"; exit 0
fi
if [ "$MODE" = rescore ]; then
  [ -n "$ONLY" ] || die "MODE=rescore 는 ONLY=행목록 필요"
  PIDS=()
  for n in ${ONLY//,/ }; do
    out=$BASE/$n; [ -f "$out/results.pkl" ] || die "results.pkl 없음: $out"
    [ -f "$out/SCORE_DONE" ] && die "$out 은 이미 채점 완료"
    # 끊긴 채점의 부분 산출물만 지운다(이 실행이 만든 새 폴더; results.pkl·ptq_stats.json·infer 로그는 유지)
    mkdir -p "$out/killed_partial_eval"; mv "$out"/eval_*.log "$out/killed_partial_eval/" 2>/dev/null || true
    rm -rf "$out"/metrics_details.json "$out"/metrics_summary.json "$out"/plots "$out"/results_nusc.json "$out"/results_nusc_tracking*.json \
           "$out"/submission_vector.json "$out"/tracking "$out"/tracking_raw "$out"/SCORE_FAIL "$out"/planning_nusc.json "$out"/planning.log
    score_bg "$out"; PIDS+=($(cat "$out/.score.pid"))
  done
  fail=0; for p in "${PIDS[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || die "재채점 실패"; log "=== 재채점 완료: $ONLY"; exit 0
fi
if [ "$MODE" = bbdec ]; then
  # docs/ptq_nuscenes_20261109.md §2 규칙: train 탐침 (a)·(b) 중 비0 사례가 있으면 amax 보강, 없으면 6 층 제외.
  [ -f "$PROBE_DIR/probe_fp32.json" ] && [ -f "$PROBE_DIR/probe_int8_bbdec.json" ] || die "탐침 결과 없음(MODE=probe 먼저)"
  nz=$($PY - "$PROBE_DIR/probe_fp32.json" "$PROBE_DIR/probe_int8_bbdec.json" <<'PYEOF'
import sys, json
n = 0
for p in sys.argv[1:]:
    d = json.load(open(p)); n += sum(v["nonzero_frames"] for v in d["summary"].values())
    n += sum(v["n"] for v in d.get("probe_quant_nonzero_pass", {}).values())
print(n)
PYEOF
)
  if [ "$nz" -gt 0 ]; then EGO_ARGS=(--ego-amax-json "$PROBE_DIR/probe_fp32.json" "$PROBE_DIR/probe_int8_bbdec.json"); RULE="amax 보강(train 비0 $nz 건)"
  else EGO_ARGS=(--exclude-ego-out); RULE="6 층 제외(train 비0 0 건)"; fi
  log "ego 규칙: $RULE → ${EGO_ARGS[*]}"
  ONLY=int8_bbdec
  if [ -e "$BASE/int8_bbdec" ]; then   # 12:44 중단된 시도(추론 로그만)는 기록으로 옮겨 둔다
    [ -f "$BASE/int8_bbdec/results.pkl" ] && die "$BASE/int8_bbdec/results.pkl 이 이미 있다"
    mv "$BASE/int8_bbdec" "$BASE/int8_bbdec_failed_1244"
  fi
fi
for r in "${ROWS[@]}"; do IFS='|' read -r name p q s <<< "$r"; sel "$name" || continue
  [ -e "$BASE/$name" ] && die "출력 폴더가 이미 있다: $BASE/$name (덮어쓰지 않음)"; done
mkdir -p "$BASE"


PIDS=()
if [ "$MODE" = main ] && [ "$SMOKE" != 1 ] && sel mixed_rescorefix && [ ! -e "$BASE/mixed_rescorefix" ]; then
  # 기존 rescorefix 추론(학습 정밀도)의 지각 지표를 같은 results.pkl 로 채점(GPU 불필요). 기존 폴더는 읽기만 한다.
  mkdir -p "$BASE/mixed_rescorefix"; ln -s "$(readlink -f "$RSF/results.pkl")" "$BASE/mixed_rescorefix/results.pkl"
  score_bg "$BASE/mixed_rescorefix"; PIDS+=($(cat "$BASE/mixed_rescorefix/.score.pid"))
fi

exec 8>"$GPU0_LOCK"
log "GPU0 잠금 대기: $GPU0_LOCK"; flock 8 || die "GPU0 잠금 실패"; log "GPU0 잠금 획득"
for r in "${ROWS[@]}"; do
  IFS='|' read -r name prec quant scope <<< "$r"; sel "$name" || continue
  out="$BASE/$name"; mkdir -p "$out"
  log "=== $name: precision=$prec quant=$quant scope=$scope limit=$LIMIT"
  extra=(); [ "$name" = int8_bbdec ] && extra=("${EGO_ARGS[@]}")
  $PY tools/quant/ptq_fakequant.py "$CFG" "$CKPT" --out "$out/results.pkl" --precision "$prec" --quant "$quant" --scope "$scope" \
      --limit "$LIMIT" "${extra[@]}" 2>&1 | tee "$out/infer_$(date +%m%d_%H%M).log" | grep -v "it/s\]" || die "추론 실패: $name"
  [ -f "$out/results.pkl" ] || die "results.pkl 없음: $out"
  if [ "$SMOKE" != 1 ]; then score_bg "$out"; PIDS+=($(cat "$out/.score.pid")); fi
done
exec 8>&-
log "GPU0 잠금 해제(추론 끝)"

if [ "$SMOKE" = 1 ]; then
  # 50 표본 출력 비교(지표 아님): fp32_a 대비 계획 궤적 차이, 계획 L2(GT 대비, 미래 GT 완비 표본), 검출·지도 출력 통계.
  $PY - "$BASE" "$RSF/results.pkl" "${ROWS[@]}" <<'PYEOF'
import sys, pickle, functools, json
import numpy as np, torch
base, rsf, rows = sys.argv[1], sys.argv[2], [r.split("|")[0] for r in sys.argv[3:]]
_tl = torch.load; torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
def ld(p, n=None):
    r = pickle.load(open(p, "rb")); return [x.get("img_bbox", x) for x in (r[:n] if n else r)]
R = {k: ld(f"{base}/{k}/results.pkl") for k in rows}
N = len(R[rows[0]]); R["rescorefix_first50(mixed,test.py)"] = ld(rsf, N)
torch.load = _tl
infos = pickle.load(open("data/infos/nuscenes_infos_val.pkl", "rb")); infos = infos["infos"] if isinstance(infos, dict) else infos
def a(v):
    v = v.tensor if hasattr(v, "tensor") else v
    return v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, np.float64)
def l2(res):
    e = []
    for i, r in enumerate(res):
        m = np.asarray(infos[i]["gt_ego_fut_masks"]);
        if not (m == 1).all(): continue
        gt = np.cumsum(np.asarray(infos[i]["gt_ego_fut_trajs"], np.float64), 0)[:6, :2]
        d = np.linalg.norm(a(r["plan_temp_2hz"])[:6, :2] - gt, axis=-1)
        e.append(np.mean([d[:2].mean(), d[:4].mean(), d[:6].mean()]))
    return float(np.mean(e)), len(e)
ref = R["fp32_a"]
print(f"{'row':38s} {'planL2avg(GT)':>13s} {'n':>3s} {'plan|Δ|max vs fp32_a':>20s} {'plan|Δ|med':>10s} {'det>0.3':>8s} {'map>0.3':>8s} {'finite':>6s}")
for k, res in R.items():
    L, n = l2(res)
    dp = [float(np.abs(a(x["plan_temp_2hz"]) - a(y["plan_temp_2hz"])).max()) for x, y in zip(res, ref)]
    det = np.mean([(a(x["scores_3d"]) > 0.3).sum() for x in res]); mp = np.mean([(a(x["scores"]) > 0.3).sum() for x in res])
    fin = all(np.isfinite(a(x["boxes_3d"])).all() and np.isfinite(a(x["plan_temp_2hz"])).all() for x in res)
    print(f"{k:38s} {L:13.4f} {n:3d} {max(dp):20.4f} {np.median(dp):10.4f} {det:8.1f} {mp:8.1f} {str(fin):>6s}")
PYEOF
  log "=== SMOKE 완료"; exit 0
fi

log "채점 대기: ${PIDS[*]}"
fail=0
for p in "${PIDS[@]}"; do wait "$p" || fail=1; done
ls "$BASE"/*/SCORE_FAIL 2>/dev/null && fail=1
[ $fail = 0 ] || die "채점 실패 — $BASE/*/SCORE_FAIL·eval_*.log 확인"
for n in mixed_rescorefix fp32_a fp32_b int8_bb fp8_bb int8_bbdec; do
  [ -f "$BASE/$n/SCORE_DONE" ] || { log "$n 채점 미완 — 요약은 모든 행 완료 뒤(MODE=bbdec 마지막 단계)에서"; exit 0; }
done

# ---- 요약 표
$PY - "$BASE" "$OLD" "$RSF" <<'PYEOF'
import sys, json, re, glob, ast, os
base, old, rsf = sys.argv[1:4]
def perc_from_log(d):
    logs = sorted(glob.glob(f"{d}/eval_*.log"))
    for lg in reversed(logs):
        txt = open(lg, errors="ignore").read()
        m = [x for x in re.findall(r"^\{'mAP'.*\}$", txt, re.M)]
        if m: return ast.literal_eval(m[-1])
    raise SystemExit(f"지표 줄을 못 찾음: {d}")
def row(name, pd, pl):
    p = perc_from_log(pd); q = json.load(open(f"{pl}/planning_nusc.json"))
    return dict(row=name, mAP=p["mAP"], NDS=p["NDS"], map_mAP=p["mAP_normal"], AMOTA=p["tracking/amota"], AMOTA_raw=p["tracking_raw/amota"],
                L2_1s=q["L2"]["1s"], L2_2s=q["L2"]["2s"], L2_3s=q["L2"]["3s"], L2_avg=q["L2"]["avg"],
                col_avg=q["obj_box_col"]["avg"], col_3s=q["obj_box_col"]["3s"], car_minADE=p.get("car_min_ade_err"))
rows = [row("mixed_orig(11-05 지각 / 11-06 rescorefix 계획)", old, rsf), row("mixed_rescorefix", f"{base}/mixed_rescorefix", rsf)]
for n in ["fp32_a", "fp32_b", "int8_bb", "fp8_bb", "int8_bbdec"]:
    if os.path.exists(f"{base}/{n}/SCORE_DONE"): rows.append(row(n, f"{base}/{n}", f"{base}/{n}"))
json.dump(rows, open(f"{base}/summary.json", "w"), indent=1, ensure_ascii=False)
ks = ["mAP", "NDS", "map_mAP", "AMOTA", "AMOTA_raw", "car_minADE", "L2_avg", "col_avg"]
print("| 행 | " + " | ".join(ks) + " |"); print("|---" * (len(ks) + 1) + "|")
for r in rows: print(f"| {r['row']} | " + " | ".join(f"{r[k]:.4f}" for k in ks) + " |")
print("요약:", f"{base}/summary.json")
PYEOF
log "=== 완료"
