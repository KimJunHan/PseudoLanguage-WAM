#!/bin/bash
# 수정(2026-12-01): 사용자 승인 "고칠 후보 A 진행"(12-01 09:3x) — 새 파일. 설계·관문 docs/nusc_plan_l2_regression_diag_20261201.md §4 A·§6.
#   바탕 = scripts/nuscenes/dn_final_chain_20261127.sh(11-30 wait 수정판)의 함수들. 실행은 사본으로(*.run_<시각>.sh).
#   순서: 2단계(언어 최종과 같은 1 GPU × 8 × 누적 6, G=6, 35,160 iter, 시작 = 언어 + DN 1단계 EMA) 스모크(optimizer step 2) → 본 학습
#     → EMA 변환·링크 → train 전수 plan_scorer 덤프 → 사전 등록 관문(tools/diag/nusc_plan_l2_gate.py, 원시 argmax L2 avg ≤ 0.465)
#     → FAIL 이면 여기서 멈춤(보고). PASS 면 MCMC 정답(v2.3 같은 인자) → SFT 스모크 → SFT 시드 0·1·2 를 GPU2 에서 차례로
#     → 시드마다(뒤에서) train(scene_stride 4) splat 선택 → val 결정적 평가 1회 + 계획 평가 → 3 시드 요약.
#   GPU: GPU2 만(사용자 지정). GPU1(CARLA)·GPU3(MeanFlow)는 쓰지 않는다. GPU0 은 파일 $R/ALLOW_GPU0 가 있을 때만(NAVSIM 덤프가 끝난 뒤
#     사용자가 확인하고 만든다) 평가·덤프 후보에 더한다. SFT 학습은 늘 GPU2 에서 차례로.
#   보호: B2D 폴드 A/B 로그의 VK_ERROR_DEVICE_LOST 개수가 늘거나 STOP 파일($R/STOP)이 있으면 우리 작업을 모두 끝내고 멈춘다.
#   수치 문제(NaN/Inf)·EMA 재개 오류는 재시도하지 않고 멈춘다. 건너뛰기·무시 없음. val 은 시드마다 최종 1회(val_use.jsonl 기록).
set -u
set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export HIPAD_ALLOW_GPU0=1 PLAN_SCORER_ALLOW_GPU=2   # GPU0 은 아래 gpus_ok 가 ALLOW_GPU0 파일 있을 때만 고른다
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
PY=$PYB/python
R=results/nusc_dn_g6_20261201
LOG=$R/run.log
STOP=$R/STOP
mkdir -p "$R" "$R/claims"
SEEDS=${SEEDS:-"0 1 2"}
MAX_RETRY=${MAX_RETRY:-2}
MARGIN=10
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
NUMPAT="FloatingPointError|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"
NEED2=30; NEED3=30; NEEDE=30
GATE_THRESH=0.465   # 사전 등록(docs §6) — 바꾸지 않는다

C2=configs/nuscenes/dn_final/lang_g6/stage2/train.py
C3=configs/nuscenes/dn_final/lang_g6/mcmc_sft/sft_mcmc.py
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
TAG=lang_g6
S2=hipad_nusc_dnfinal_lang_g6_stage2; IT2=35160
S3=hipad_nusc_dnfinal_lang_g6_stage3_sft_mcmc; IT3=7032
FIN1=results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth
FIN2=results/hipad_nusc_dnfinal_lang_g6_stage2_final_ema.pth
TGT=results/mcmc_sft/dnfinal_lang_g6_v23
GATE=$R/gate_stage2_train.json

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; kill_active; exit 1; }
exec 7>"$R/.chain.lock"; flock -n 7 || { echo "이미 실행 중($R/.chain.lock)"; exit 1; }
gpus_ok() { echo 2; [ -f "$R/ALLOW_GPU0" ] && echo 0; }
ACTIVE=()
kill_active() {
    local p
    for p in "${ACTIVE[@]:-}"; do [ -n "$p" ] && kill -TERM -- -"$p" 2>/dev/null; done
    sleep 20
    for p in "${ACTIVE[@]:-}"; do [ -n "$p" ] && kill -KILL -- -"$p" 2>/dev/null; done
    ACTIVE=(); return 0
}
kill_all_ours() {   # 하위 셸이 띄운 작업까지(claims 의 pid = 프로세스 그룹)
    local f p
    for f in "$R"/claims/gpu*; do [ -f "$f" ] || continue; p=$(basename "$f"); p=${p##*.}; kill -TERM -- -"$p" 2>/dev/null; done
    sleep 20
    for f in "$R"/claims/gpu*; do [ -f "$f" ] || continue; p=$(basename "$f"); p=${p##*.}; kill -KILL -- -"$p" 2>/dev/null; done
    kill_active
}
devlost() { grep -rho --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
if [ -f "$R/devlost_base" ]; then DL0=$(cat "$R/devlost_base"); else DL0=$(devlost); echo "$DL0" > "$R/devlost_base"; fi
guard() {
    [ -f "$STOP" ] && { log "STOP 파일 → 우리 작업 정리 후 중지"; return 3; }
    local n; n=$(devlost)
    [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 우리 작업 정리 후 중지"; return 4; }
    return 0
}
watch() {   # watch <pid...>: 끝날 때까지 60 초마다 guard
    local rc=0 p g alive
    while :; do
        alive=0
        for p in "$@"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $alive = 0 ] && break
        sleep 60
        guard; g=$?
        [ $g != 0 ] && { kill_all_ours; log "[중단] 보호 장치 rc=$g"; exit $g; }
    done
    for p in "$@"; do wait "$p"; local r=$?; [ $r -ne 0 ] && [ $rc -eq 0 ] && rc=$r; done
    local keep=(); for p in "${ACTIVE[@]:-}"; do case " $* " in *" $p "*) ;; *) [ -n "$p" ] && keep+=("$p") ;; esac; done
    ACTIVE=("${keep[@]:-}")
    return $rc
}
bg() {   # bg <gpus> <필요GB> <logfile> <명령...>
    local gpus=$1 need=$2 lf=$3; shift 3
    CUDA_VISIBLE_DEVICES=$gpus setsid "$@" > "$lf" 2>&1 < /dev/null 7>&- &
    BGPID=$!; ACTIVE+=("$BGPID")
    local g; for g in ${gpus//,/ }; do echo "$need $(date +%s)" > "$R/claims/gpu$g.$BGPID"; done
}
gpu_free_mib() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
pending_mib() {   # 최근 10 분 안에 띄운(아직 메모리를 다 잡지 않았을 수 있는) 우리 작업 예약분
    local g=$1 f p need t now s=0; now=$(date +%s)
    for f in "$R"/claims/gpu"$g".*; do [ -f "$f" ] || continue; p=${f##*.}
        kill -0 "$p" 2>/dev/null || { rm -f "$f"; continue; }
        read -r need t < "$f"; [ $((now - t)) -lt 600 ] && s=$((s + need * 1024)); done
    echo $s
}
free_list() {   # free_list <필요 GB> → 조건 맞는 GPU(GPU2, ALLOW_GPU0 파일 있으면 GPU0)
    local g f out=()
    for g in $(gpus_ok); do f=$(gpu_free_mib "$g") || continue
        [ $((f - $(pending_mib "$g"))) -ge $((($1 + MARGIN) * 1024)) ] && out+=("$g"); done
    echo "${out[@]:-}"
}
wait_gpus() {   # wait_gpus <개수> <필요 GB> → GPUS
    local k=$1 need=$2 l
    while :; do
        guard || { kill_all_ours; exit 3; }
        read -r -a l <<< "$(free_list "$need")"
        [ ${#l[@]} -ge "$k" ] && { GPUS=$(IFS=,; echo "${l[*]:0:$k}"); return 0; }
        log "여유 GPU ${#l[@]}장(${l[*]:-없음}) < 필요 $k장(각 ${need}+${MARGIN} GB) → 5분 뒤 다시"; sleep 300
    done
}

resume_ckpt() {
    local wd=$1 c n
    for c in "$wd/latest.pth" $(ls -t "$wd"/iter_*.pth 2>/dev/null | grep -v _ema); do
        [ -f "$c" ] || continue
        n=$(basename "$(readlink -f "$c")" .pth); n=${n#iter_}
        [ -f "$wd/ema_iter_$n.pth" ] || continue
        $PY -c "import torch,sys; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$c" 2>/dev/null && { echo "$c"; return 0; }
        log "재개 후보 $c 를 읽지 못함 — 이전 체크포인트 확인" >&2
    done
    return 0
}
train() {   # train <cfg> <wd> <N> <GB> <port> <max_iter> [추가 인자...]
    local cfg=$1 wd=$2 n=$3 need=$4 port=$5 mx=$6; shift 6
    local extra=("$@") try=0 rc rs tlog
    mkdir -p "$wd"
    if [ -f "$wd/.ndev" ]; then [ "$(cat "$wd/.ndev")" = "$n" ] || die "$wd 는 GPU $(cat "$wd/.ndev")장으로 시작됨 — $n 장으로 재개 불가"; else echo "$n" > "$wd/.ndev"; fi
    while :; do
        [ -f "$wd/iter_$mx.pth" ] && [ -f "$wd/ema_iter_$mx.pth" ] && { log "학습 완료 $wd"; return 0; }
        wait_gpus "$n" "$need"
        local args=(--no-validate --work-dir "$wd" --seed 0)
        rs=$(resume_ckpt "$wd"); [ -n "$rs" ] && args+=(--resume-from "$rs")
        [ ${#extra[@]} -gt 0 ] && args+=("${extra[@]}")
        tlog="$wd/train_stdout_$(date +%m%d_%H%M)_try$try.log"
        log "TRAIN $cfg → $wd GPU[$GPUS] (N=$n, 재개=${rs:-없음}, 시도 $try/$MAX_RETRY)"
        if [ "$n" = 1 ]; then bg "$GPUS" "$need" "$tlog" $PY tools/train.py "$cfg" "${args[@]}"
        else bg "$GPUS" "$need" "$tlog" $PYB/torchrun --nproc_per_node="$n" --master_port="$port" tools/train.py "$cfg" --launcher pytorch "${args[@]}"; fi
        echo "$BGPID" > "$wd/.pgid"
        watch "$BGPID"; rc=$?
        [ $rc -eq 0 ] && [ -f "$wd/iter_$mx.pth" ] && [ -f "$wd/ema_iter_$mx.pth" ] && { log "학습 완료 $wd"; return 0; }
        tail -n 400 "$tlog" | grep -qiE "$NUMPAT" && die "수치 문제 또는 EMA 재개 오류(rc=$rc, $tlog) — 재개하지 않음. 원인 수정 후 수동 재시작"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "재시도 초과 rc=$rc ($tlog)"
        log "비정상 종료 rc=$rc ($tlog) → 60초 뒤 저장 지점에서 재개 ($try/$MAX_RETRY)"; sleep 60
    done
}
ema_convert() { [ -f "$1/iter_$2_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$1" "$2" --config "$3" >> "$LOG" 2>&1 || die "EMA 변환 실패: $1 $2"; }
link_final() {
    local tgt; tgt="$(basename "$2")/iter_$3_ema.pth"
    [ -f "$2/iter_$3_ema.pth" ] || die "없음: $2/iter_$3_ema.pth"
    if [ -L "$1" ]; then [ "$(readlink "$1")" = "$tgt" ] || die "$1 → $(readlink "$1") (기대 $tgt) — 수동 확인"
    else ln -s "$tgt" "$1" || die "링크 실패 $1"; fi
    log "링크 $1 → $tgt"
}
det_check() {
    HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=$1 $PY - <<'PYEOF' >> "$LOG" 2>&1 || die "HIPAD_DAF_DETERMINISTIC=1 확인 실패"
import os, sys
sys.path.insert(0, ".")
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1")
PYEOF
}
smoke_train() {   # smoke_train <cfg> <wd> <N> <GB> <port> <G> [cfg-options...]
    local cfg=$1 wd=$2 n=$3 need=$4 port=$5 g=$6; shift 6
    local it=$((2 * g))
    [ -f "$wd/SMOKE_OK" ] && return 0
    rm -rf "$wd"; mkdir -p "$wd"   # 스모크 폴더만(실험 기록 아님)
    wait_gpus "$n" "$need"
    local opts=(--cfg-options runner.max_iters=$it checkpoint_config.interval=$it log_config.interval=1 "$@")
    log "스모크 $cfg GPU[$GPUS] N=$n, $it iter(optimizer step 2)"
    if [ "$n" = 1 ]; then bg "$GPUS" "$need" "$wd/stdout.log" $PY tools/train.py "$cfg" --no-validate --work-dir "$wd" --seed 0 "${opts[@]}"
    else bg "$GPUS" "$need" "$wd/stdout.log" $PYB/torchrun --nproc_per_node="$n" --master_port="$port" tools/train.py "$cfg" --launcher pytorch \
            --no-validate --work-dir "$wd" --seed 0 "${opts[@]}"; fi
    watch "$BGPID" || die "스모크 실패: $wd/stdout.log"
    [ -f "$wd/iter_$it.pth" ] && [ -f "$wd/ema_iter_$it.pth" ] || die "스모크 체크포인트/EMA 없음: $wd"
    $PY - "$wd" "$it" >> "$LOG" 2>&1 <<'PYEOF' || die "스모크 손실 검사 실패: $wd"
import glob, json, math, sys
wd, it = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for f in glob.glob(f"{wd}/*.log.json") for l in open(f) if '"mode": "train"' in l]
assert len(rows) >= it, (len(rows), it)
for r in rows:
    for k, v in r.items():
        if "loss" in k and isinstance(v, (int, float)):
            assert math.isfinite(v), (k, v, r["iter"])
print(f"[OK] 스모크 {wd}: train 기록 {len(rows)}, 손실 유한, 최대 메모리 {max(r.get('memory', 0) for r in rows)} MiB, loss {rows[-1].get('loss')}")
PYEOF
    touch "$wd/SMOKE_OK"
    log "$(grep "\[OK\] 스모크 $wd" "$LOG" | tail -1)"
}


# ---------------------------------------------------------------- 시드 평가(하위 셸): train 선택 → val 1회 → 계획 평가
seed_eval() {
    local s=$1 wd=results/${S3}_s$1 out=results/eval_${S3}_s$1_ema_det_sel
    local ck=$wd/iter_${IT3}_ema.pth sel=$out/splat_rescore_trainsel
    ( ACTIVE=(); LOG=$R/${TAG}_seed$s.log
      mkdir -p "$out"
      if [ ! -f "$sel/cfg_options.txt" ]; then
          wait_gpus 1 "$NEEDE"; det_check "$GPUS"
          log "[$TAG] 시드 $s splat 선택 train 기록(scene_stride 4) GPU[$GPUS]"
          bg "$GPUS" "$NEEDE" "$out.splat_sel_dump.log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/select_splat_rescore.py dump "$TEST" "$ck" \
              --out "$sel" --scene_stride 4 --cfg-options "$BOX"
          watch "$BGPID" || die "splat 선택 train 기록 실패: $out.splat_sel_dump.log"
          CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$ck" \
              > "$out.splat_sel.log" 2>&1 || die "splat 선택 실패: $out.splat_sel.log"
      fi
      read -r -a SELOPT < "$sel/cfg_options.txt"
      log "[$TAG] 시드 $s rescore 설정(train 선택): ${SELOPT[*]}"
      if [ ! -f "$out/metrics_summary.json" ]; then
          wait_gpus 1 "$NEEDE"; det_check "$GPUS"
          echo "{\"arm\": \"$TAG\", \"seed\": $s, \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$ck\", \"cfg_options\": \"${SELOPT[*]}\", \"out\": \"$out\"}" >> "$R/val_use.jsonl"
          log "[$TAG] 시드 $s val 결정적 평가(1회) GPU[$GPUS] → $out"
          bg "$GPUS" "$NEEDE" "$out/eval_$(date +%m%d_%H%M).log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py "$TEST" "$ck" --eval bbox \
              --out "$out/results.pkl" --cfg-options evaluation.jsonfile_prefix="$out" "${SELOPT[@]}" cudnn_benchmark=False
          watch "$BGPID" || die "val 평가 실패: $out"
          [ -f "$out/metrics_summary.json" ] || die "metrics_summary.json 없음: $out"
      fi
      if [ ! -f "$out/planning_nusc.json" ]; then
          CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" \
              > "$out/planning_eval.log" 2>&1 || die "계획 평가 실패: $out"
      fi
      log "[$TAG] 시드 $s 최종 평가 완료: $out" ) 7>&-
}

summary() {
    local SUM=results/${S3}_3seed_det_sel_summary.txt
    $PY - "$S3" "$SEEDS" "$TAG" "$GATE" > "$SUM" <<'PYEOF' || die "요약 실패"
import ast, glob, json, re, sys, numpy as np
S3, seeds, tag, gate = sys.argv[1], sys.argv[2].split(), sys.argv[3], sys.argv[4]
def last_metrics(out):
    logs = sorted(glob.glob(f"{out}/eval_*.log"))
    for l in reversed(open(logs[-1]).read().splitlines()):
        if l.startswith("{'mAP'"):
            return {k: (float(v) if isinstance(v, str) else v) for k, v in
                    ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", l)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")
O = [f"results/eval_{S3}_s{s}_ema_det_sel" for s in seeds]
P = [json.load(open(f"{o}/planning_nusc.json")) for o in O]
M = [last_metrics(o) for o in O]
g = json.load(open(gate))
print(f"{S3} ({tag}) 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore, val 시드당 1회")
print(f"2단계 판 = 1 GPU × 8 × 누적 6, G=6(언어 최종과 같음), 시작 = 언어 + DN 1단계 EMA. 관문(train 원시 L2 avg ≤ {g['thresh']}): "
      f"{g['raw']['avg']:.4f} → {g['verdict']} (DDP2·G=3 판 0.4974, 언어 최종 0.4559)")
tgt = {"mAP": .4290, "NDS": .5467, "mAP_normal": .5729, "tracking/amota": .4241}
ref = {"mAP": .4248, "NDS": .5339, "mAP_normal": .5548, "tracking/amota": .4022}
ddp = {"mAP": .4409, "NDS": .5399, "mAP_normal": .5548, "tracking/amota": .4250}
for k in ("mAP", "NDS", "mAP_normal", "tracking/amota", "tracking_raw/amota", "mATE", "mAVE"):
    v = np.array([m[k] for m in M])
    extra = (f"  목표 {tgt[k]:.4f}({'넘음' if v.mean() > tgt[k] else '못 넘음'}) 언어 최종 {ref[k]:.4f} 언어+DN(DDP2 2단계) {ddp[k]:.4f}"
             if k in tgt else "")
    print(f"{k:20s} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}{extra}")
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}")
print("비교(계획): 언어 최종 L2 1s/2s/3s/avg .230/.460/.784/.491 · 충돌 avg 0.041 % (results/eval_prevfinal_m{0,1,2}_ema_det_sel)")
print("          언어+DN(DDP2 2단계) L2 .260/.491/.809/.520 · 충돌 avg 0.044 % (results/eval_hipad_nusc_dnfinal_lang_stage3_sft_mcmc_s{0,1,2}_ema_det_sel)")
print("          HiP-AD 논문 Table 3: L2 0.28/0.53/0.87 avg 0.56 · 충돌 0.01/0.05/0.15 avg 0.07 %")
PYEOF
    cat "$SUM" | tee -a "$LOG"
}

# ---------------------------------------------------------------- 시작
log "=== nuScenes 계획 L2 분리 실험(후보 A, G=6 2단계) 시작 SEEDS=[$SEEDS] (DEVICE_LOST 기준 $DL0, GPU $(gpus_ok | tr '\n' ' ')) ==="
for f in "$C2" "$C3" "$TEST" tools/train.py tools/test.py tools/ema_to_ckpt.py tools/plan_scorer/dump_plan_feats.py tools/mcmc_sft/gen_mcmc_targets.py \
         tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/diag/nusc_plan_l2_gate.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
[ -f "$FIN1" ] || die "없음: $FIN1"
grep -q "\"./$FIN1\"" "$C2" || die "$C2 load_from ≠ $FIN1"
grep -q "\"./$FIN2\"" "$C3" || die "$C3 load_from ≠ $FIN2"
grep -q "$TGT/targets_mcmc.npz" "$C3" || die "$C3 정답 경로 ≠ $TGT"
grep -q "GATE_THRESH=0.465" "$0" || die "관문 문턱이 사전 등록 값(0.465)과 다르다"
log "CPU 검사 통과"

SM=$R/smoke
mkdir -p "$SM"
[ -f "results/$S2/iter_$IT2.pth" ] || smoke_train "$C2" "$SM/s2_g6" 1 "$NEED2" 0 6
train "$C2" "results/$S2" 1 "$NEED2" 0 "$IT2"
ema_convert "results/$S2" "$IT2" "$C2"
link_final "$FIN2" "results/$S2" "$IT2"
CK2=results/$S2/iter_${IT2}_ema.pth

DUMP=results/${S2}_ema_plan_scorer/dump_train
if [ ! -f "$DUMP/manifest.json" ] || [ "$(ls "$DUMP"/shard_*.npz 2>/dev/null | wc -l)" -lt 28 ]; then
    mkdir -p "$(dirname "$DUMP")"
    wait_gpus 1 "$NEEDE"
    log "[$TAG] train 전수 덤프(2단계 EMA, $TEST) GPU[$GPUS]"
    bg "$GPUS" "$NEEDE" "$(dirname "$DUMP")/dump_train.log" $PY tools/plan_scorer/dump_plan_feats.py "$TEST" "$CK2" --split train --out "$DUMP" --workers 8
    watch "$BGPID" || die "train 덤프 실패($(dirname "$DUMP")/dump_train.log)"
fi
INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
CUDA_VISIBLE_DEVICES="" $PY tools/diag/nusc_plan_l2_gate.py "$DUMP" --info "$INFO" --out "$GATE" --thresh "$GATE_THRESH" >> "$LOG" 2>&1; grc=$?
[ -f "$GATE" ] || die "관문 계산 실패(rc=$grc)"
log "[관문] $($PY -c "import json; g=json.load(open('$GATE')); print(f\"원시 L2 avg {g['raw']['avg']:.4f} (1s {g['raw']['1s']:.4f}) ≥9 m/s 1s {g['by_speed']['9-99']['raw']['1s']:.4f} → {g['verdict']} (문턱 {g['thresh']})\")")"
if [ $grc -ne 0 ]; then
    log "=== 관문 FAIL → H2(2단계 DDP 판) 기각. MCMC·SFT 를 진행하지 않고 멈춘다(사용자 보고) ==="
    touch "$R/GATE_FAIL"; exit 0
fi
touch "$R/GATE_PASS"

if [ ! -f "$TGT/targets_mcmc.npz" ]; then
    mkdir -p results/mcmc_sft
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
        --no_reverse_m 0.05 > results/mcmc_sft/gen_dnfinal_${TAG}_v23.log 2>&1 || die "정답 생성 실패(results/mcmc_sft/gen_dnfinal_${TAG}_v23.log)"
    [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
fi
log "[$TAG] MCMC 정답: $TGT/targets_mcmc.npz"
smoke_train "$C3" "$SM/s3" 1 "$NEED3" 0 6 load_from="$FIN2"

EV=()
for s in $SEEDS; do
    guard || { kill_all_ours; exit 3; }
    wd=results/${S3}_s$s
    train "$C3" "$wd" 1 "$NEED3" 0 "$IT3" --seed "$s"
    ema_convert "$wd" "$IT3" "$C3"
    touch "$wd/SFT_DONE"
    seed_eval "$s" & EV+=($!)
    log "[$TAG] 시드 $s SFT 완료 → 평가 하위 셸 $! (기록 $R/${TAG}_seed$s.log)"
done
# 평가 하위 셸은 이 셸의 자식 → 직접 wait 가능
rc=0; for p in "${EV[@]}"; do wait "$p" || rc=1; done
for s in $SEEDS; do grep -q "시드 $s 최종 평가 완료" "$R/${TAG}_seed$s.log" || rc=1; done
[ $rc = 0 ] || die "시드 평가 실패($R/${TAG}_seed*.log)"
summary
log "=== 전체 완료 (val 사용 기록 $R/val_use.jsonl) ==="
