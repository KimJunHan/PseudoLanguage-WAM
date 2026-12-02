#!/bin/bash
# 수정(2026-11-09): N-A13 — NAVSIM PTQ(학습 후 양자화) 정확도 표: 행별 navtest 추론(tools/quant/ptq_navsim.py) → EPDMS 채점. 새 파일.
#   nuScenes 판 scripts/nuscenes/run_ptq_20261109.sh 의 NAVSIM 이식. 배포 구성(결정 11-09) = 백본+FPN INT8, 디코더 16비트 유지 → 주 행 int8_bb.
#   행(이름|정밀도|양자화|범위) — 기본 정밀도는 config 그대로(mixed: 백본 fp16 auto_fp16, FPN bf16, 디코더는 config 그대로):
#     mixed_a / mixed_b  원 정밀도 2 회(잡음 바닥: DAF atomicAdd 비결정성)
#     int8_bb            백본+FPN W8(출력 채널별)A8(텐서별) INT8 — 배포 구성
#     int8_bbdec         + 디코더 nn.Linear INT8(교사 융합 QwenTokenAttn 제외) — QAD 판단용(N-C6). ego DAF 출력 사영 규칙 = MODE=probe 결과 필요
#     fp8_bb             백본+FPN FP8 e4m3
#     (ONLY 로 추가 가능: fp32_a, int8_bb_fp32 — 정밀도 효과와 양자화 효과를 떼어 볼 때)
#   보정 = navtrain 전용 창 64 × 4 프레임(seed 0). navtest·navhard 프레임 token 과 겹치면 도구가 멈춘다. navtest 로 아무것도 고르지 않는다.
#   채점: LIMIT_SCENES=0(전체 navtest) → 체인과 같은 tools/navsim/run_navsim_eval_cpu8.sh(scripts/navsim/navsim_env.sh 를 source 한 하위 셸),
#         LIMIT_SCENES>0 → tools/quant/navsim_epdms_subset.sh(같은 채점 + 장면 필터 token). 채점은 CPU(GPU 안 보임) 백그라운드, 실패하면 멈춘다.
#   GPU: GPU=0(기본, 공용, HIPAD_ALLOW_GPU0=1) 이면 추론 구간 동안 /tmp/claude-500/gpu0_timing.lock 을 잡는다(채점 subshell 은 fd 를 닫는다 —
#        nuScenes 판에서 고친 "잠금 fd 상속" 결함). GPU=3(NAVSIM 전용) 이면 잠금 없음. 프로세스 메모리 상한 MAX_GPU_GB(기본 20).
#   사용:
#     source /home1/irteam/data-vol1/hipad_env.sh
#     CFG=configs/navsim/v2_teacher/stage2/test_e3_nuim.py CKPT=<S2 EMA> TAG=<이름> [LIMIT_SCENES=50] [ONLY=mixed_a,int8_bb] \
#       setsid nohup bash scripts/navsim/run_ptq_navsim_20261109.sh > results/navsim_ptq_latency_20261109/<TAG>.log 2>&1 < /dev/null &
#     MODE=probe ... (int8_bbdec 전에 1 회: navtrain 창 PROBE_WINDOWS 개 ego DAF 탐침 (a) 원 / (b) int8 bb_dec)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
GPU=${GPU:-0}
case "$GPU" in 0) export HIPAD_ALLOW_GPU0=1;; 3) ;; *) die "GPU=$GPU — 0(공용) 또는 3(NAVSIM)만";; esac
export CUDA_VISIBLE_DEVICES=$GPU
check_gpu 0
CFG=${CFG:?CFG(NAVSIM 2단계 test config)}; CKPT=${CKPT:?CKPT}; TAG=${TAG:?TAG(출력 이름)}
LIMIT_SCENES=${LIMIT_SCENES:-0}; ONLY=${ONLY:-}; MODE=${MODE:-main}
CALIB_WINDOWS=${CALIB_WINDOWS:-64}; PROBE_WINDOWS=${PROBE_WINDOWS:-3000}; MAX_GPU_GB=${MAX_GPU_GB:-20}
BASE=results/navsim_ptq_latency_20261109/ptq/$TAG
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl      # 체인(run_v2_teacher_e3_nuim_20261105.sh:81)과 같은 기대 token 목록
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
GPU0_LOCK=/tmp/claude-500/gpu0_timing.lock
[ -f "$CFG" ] && [ -f "$CKPT" ] || die "config/체크포인트 없음"
ROWS=(
  "mixed_a|mixed|none|bb"
  "mixed_b|mixed|none|bb"
  "int8_bb|mixed|int8|bb"
  "int8_bbdec|mixed|int8|bb_dec"
  "fp8_bb|mixed|fp8|bb"
  "fp32_a|fp32|none|bb"
  "int8_bb_fp32|fp32|int8|bb"
)
DEFAULT_ROWS=",mixed_a,mixed_b,int8_bb,int8_bbdec,fp8_bb,"
sel() { if [ -z "$ONLY" ]; then [[ "$DEFAULT_ROWS" == *",$1,"* ]]; else [[ ",$ONLY," == *",$1,"* ]]; fi; }
lock_gpu() { if [ "$GPU" = 0 ]; then exec 8>"$GPU0_LOCK"; log "GPU0 잠금 대기"; flock 8 || die "잠금 실패"; log "GPU0 잠금 획득"; fi; }
unlock_gpu() { if [ "$GPU" = 0 ]; then exec 8>&-; log "GPU0 잠금 해제"; fi; }
PTQ() { $PY tools/quant/ptq_navsim.py "$CFG" "$CKPT" --max-gpu-gb "$MAX_GPU_GB" --calib-windows "$CALIB_WINDOWS" "$@"; }

PROBE_DIR=$BASE/ego_probe
if [ "$MODE" = probe ]; then
  [ -e "$PROBE_DIR" ] && die "탐침 폴더가 이미 있다: $PROBE_DIR"
  lock_gpu
  PTQ --out-dir "$PROBE_DIR/a_none" --precision mixed --quant none --probe-ego-windows "$PROBE_WINDOWS" 2>&1 | grep -v "it/s\]" \
      > "$BASE.probe_a.log" || die "탐침 (a) 실패"
  PTQ --out-dir "$PROBE_DIR/b_int8_bbdec" --precision mixed --quant int8 --scope bb_dec --probe-ego-windows "$PROBE_WINDOWS" 2>&1 \
      | grep -v "it/s\]" > "$BASE.probe_b.log" || die "탐침 (b) 실패"
  unlock_gpu; log "=== 탐침 완료 → $PROBE_DIR"; exit 0
fi
[ "$MODE" = main ] || die "MODE=$MODE (main|probe)"

for r in "${ROWS[@]}"; do IFS='|' read -r name p q s <<< "$r"; sel "$name" || continue
  [ -e "$BASE/$name" ] && die "출력 폴더가 이미 있다: $BASE/$name (덮어쓰지 않음)"; done
EGO_ARGS=()
if sel int8_bbdec; then   # docs/ptq_nuscenes_20261109.md §2 규칙의 NAVSIM 판(navtrain 탐침)
  PA=$PROBE_DIR/a_none/probe_none_bb.json; PB=$PROBE_DIR/b_int8_bbdec/probe_int8_bb_dec.json
  [ -f "$PA" ] && [ -f "$PB" ] || die "int8_bbdec 는 탐침 결과가 필요하다(MODE=probe 먼저): $PA $PB"
  nz=$($PY - "$PA" "$PB" <<'PYEOF'
import sys, json
n = 0
for p in sys.argv[1:]:
    d = json.load(open(p)); n += sum(v["nonzero_frames"] for v in d["summary"].values())
    n += sum(v["n"] for v in d.get("probe_quant_nonzero_pass", {}).values())
print(n)
PYEOF
)
  if [ "$nz" -gt 0 ]; then EGO_ARGS=(--ego-amax-json "$PA" "$PB"); else EGO_ARGS=(--exclude-ego-out); fi
  log "ego DAF 규칙: navtrain 비0 $nz 건 → ${EGO_ARGS[*]}"
fi
mkdir -p "$BASE"

score_bg() {  # $1 행 폴더 — CPU 채점(백그라운드). GPU0 잠금 fd 8 을 물려받지 않게 첫 줄에서 닫는다.
  local out=$1
  ( exec 8>&-
    source $NAVSIM_ENV_SH
    if [ "$LIMIT_SCENES" -gt 0 ]; then
      bash tools/quant/navsim_epdms_subset.sh "$out/navsim_pred.pkl" "$out/epdms" "$out/navtest_first$LIMIT_SCENES.pkl" \
        > "$out/score.log" 2>&1 || { echo FAIL > "$out/SCORE_FAIL"; exit 1; }
    else
      bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" > "$out/score.log" 2>&1 \
        || { echo FAIL > "$out/SCORE_FAIL"; exit 1; }
      grep -A40 "^OK: navtest" "$out/score.log" > "$out/epdms/epdms.txt"
    fi
    touch "$out/SCORE_DONE" ) &
  echo $! > "$out/.score.pid"
  log "채점 시작(백그라운드 PID $(cat "$out/.score.pid")): $out"
}

PIDS=()
lock_gpu
for r in "${ROWS[@]}"; do
  IFS='|' read -r name prec quant scope <<< "$r"; sel "$name" || continue
  out=$BASE/$name
  log "=== $name: precision=$prec quant=$quant scope=$scope limit_scenes=$LIMIT_SCENES"
  extra=(); [ "$name" = int8_bbdec ] && extra=("${EGO_ARGS[@]}")
  PTQ --out-dir "$out" --precision "$prec" --quant "$quant" --scope "$scope" --limit-scenes "$LIMIT_SCENES" "${extra[@]}" 2>&1 \
      | grep -v "it/s\]\|task/s" > "$BASE/$name.infer.log" || die "추론 실패: $name ($BASE/$name.infer.log)"
  [ -f "$out/navsim_pred.pkl" ] || die "navsim_pred.pkl 없음: $out"
  score_bg "$out"; PIDS+=($(cat "$out/.score.pid"))
done
unlock_gpu
log "채점 대기: ${PIDS[*]}"
fail=0; for p in "${PIDS[@]}"; do wait "$p" || fail=1; done
[ $fail = 0 ] || die "채점 실패 — $BASE/*/SCORE_FAIL·score.log 확인"

# ---- 요약: EPDMS·하위 점수 + 첫 행 대비 궤적 차(경로 확인용)
$PY - "$BASE" <<'PYEOF'
import sys, os, re, json, pickle, glob
import numpy as np
base = sys.argv[1]
rows = sorted(d for d in os.listdir(base) if os.path.isfile(f"{base}/{d}/SCORE_DONE"))
order = ["mixed_a", "mixed_b", "int8_bb", "int8_bbdec", "fp8_bb", "fp32_a", "int8_bb_fp32"]
rows = [r for r in order if r in rows] + [r for r in rows if r not in order]
ref = pickle.load(open(f"{base}/{rows[0]}/navsim_pred.pkl", "rb"))
out = []
for r in rows:
    txt = open(f"{base}/{r}/epdms/epdms.txt").read()
    if not txt.startswith("OK:"):
        raise SystemExit(f"{r}: epdms.txt 가 OK 가 아니다")
    sub = {}
    for line in txt.split("[devkit")[0].splitlines():
        m = re.match(r"^(\w+)\s+([-\d.eE]+)$", line.strip())
        if m:
            sub[m.group(1)] = float(m.group(2))
    p = pickle.load(open(f"{base}/{r}/navsim_pred.pkl", "rb"))
    assert set(p) == set(ref), f"{r}: 장면 집합이 {rows[0]} 와 다르다"
    d = np.array([np.abs(np.asarray(p[k])[:, :2] - np.asarray(ref[k])[:, :2]).max() for k in ref])
    st = json.load(open(f"{base}/{r}/ptq_stats.json"))
    out.append(dict(row=r, n_scenes=len(p), EPDMS=sub.get("score"), sub=sub, traj_maxabs_vs_first=float(d.max()),
                    traj_med_vs_first=float(np.median(d)), precision=st["precision"], quant=st["quant"], scope=st["scope"],
                    n_quantized=st.get("n_quantized"), infer_sec=st["infer_sec"]))
json.dump(out, open(f"{base}/summary.json", "w"), indent=1, ensure_ascii=False)
ks = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "lane_keeping"]
print("| 행 | 장면 | EPDMS | NC | DAC | TTC | EP | LK | 궤적 |Δ| 최대/중앙(첫 행 대비, m) |")
print("|---|---|---|---|---|---|---|---|---|")
for o in out:
    print(f"| {o['row']} | {o['n_scenes']} | {o['EPDMS']:.4f} | " + " | ".join(f"{o['sub'].get(k, float('nan')):.3f}" for k in ks)
          + f" | {o['traj_maxabs_vs_first']:.4f} / {o['traj_med_vs_first']:.4f} |")
print("요약:", f"{base}/summary.json")
PYEOF
log "=== 완료: $BASE"
