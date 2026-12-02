#!/bin/bash
# 수정(2026-11-30): 사용자 결정 "val 추가 기록 승인"(11-30) — 새 파일. 사전 등록 docs/splat_lang_gain_20261130.md §0(승인 분기).
#   실행은 사본으로(*.run_<시각>.sh). 두 DN 최종 체인(언어 .run_1127_2035.sh, base_dn .run_1130_0821_base_dn.sh)은 건드리지 않고 산출물만 읽는다.
#   갈래(lang, base_dn) × 시드(0,1,2) 마다:
#     조건 A: SFT EMA 체크포인트 + train 선택(splat_rescore_trainsel/cfg_options.txt·selection.json·checkpoint.txt) 이 생기면
#             → val 기록(tools/val_splat_record.py dump, rescore_mode=box, 결정적 커널) 1회, val_use.jsonl 에 purpose 표시.
#     조건 B: 기록 + 체인의 val 평가(results.pkl·planning_nusc.json) 가 생기면 → CPU eval(상자 vs 선택 splat, 체인 결과와 표본별 일치 검사).
#   6 개 모두 끝나면 → CPU: train 부분집합 AUROC 차(auroc), gate_future_rescore(보고용), 사전 등록 판정(judge).
#   GPU: 1·2 만(0·3 금지). 학습 없는 GPU 우선, 둘 다 학습 중이면 메모리 여유(40+10 GB) 확인 뒤 짧은 기록만 함께 올리고 그동안의 학습 s/iter 변화를 기록.
#   CarlaUE4 가 떠 있으면 GPU 작업을 띄우지 않고 기다린다. 검사 실패·오류는 멈춘다(건너뛰기 없음). STOP 파일: $R/STOP.
set -u
set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HIPAD_ALLOW_GPU0=0
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
R=results/splat_lang_gain_20261130
LOG=$R/run.log
STOP=$R/STOP
mkdir -p "$R"
NEED=40; MARGIN=10
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; exit 1; }
exec 7>"$R/.lock"; flock -n 7 || { echo "이미 실행 중($R/.lock)"; exit 1; }

ARMS="lang base_dn"; SEEDS="0 1 2"
test_cfg() { [ "$1" = lang ] && echo configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py || echo configs/nuscenes/dn_final/base/stage2/test.py; }
s3() { echo "hipad_nusc_dnfinal_$1_stage3_sft_mcmc"; }
ckpt() { echo "results/$(s3 "$1")_s$2/iter_7032_ema.pth"; }
cout() { echo "results/eval_$(s3 "$1")_s$2_ema_det_sel"; }
rdir() { echo "$R/val_$1_s$2"; }

train_logs() {   # GPU1·2 에서 도는 base_dn 학습의 최근 10 분 안 갱신된 log.json
    find results/hipad_nusc_dnfinal_base_dn_*/ -maxdepth 1 -name "*.log.json" -mmin -10 2>/dev/null   # results 는 링크 → 글롭으로 들어감
}
avg_time() {   # avg_time <log.json> <시작 줄> <끝 줄> → train 기록 'time' 평균
    $PY - "$@" <<'PYEOF'
import json, sys
f, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
L = open(f).read().splitlines()[a:b]
t = [json.loads(l)["time"] for l in L if '"mode": "train"' in l]
print(f"{sum(t) / len(t):.3f}({len(t)})" if t else "없음(0)")
PYEOF
}
pick_gpu() {   # → GPU (학습 없는 GPU 우선, 아니면 메모리 여유 있는 공유), SHARED=0/1
    local g f n best=""
    pgrep -f CarlaUE4 > /dev/null && return 1
    for g in 1 2; do
        f=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1) || continue
        [ "$f" -ge $(((NEED + MARGIN) * 1024)) ] || continue
        n=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader | grep -c .)
        if [ "$n" = 0 ]; then GPU=$g; SHARED=0; return 0; fi
        [ -z "$best" ] && best=$g
    done
    [ -n "$best" ] && { GPU=$best; SHARED=1; return 0; }
    return 1
}

run_dump() {   # run_dump <arm> <seed>
    local arm=$1 s=$2 ck sel out tl lf
    ck=$(ckpt "$arm" "$s"); sel=$(cout "$arm" "$s")/splat_rescore_trainsel; out=$(rdir "$arm" "$s")
    [ "$(cat "$sel/checkpoint.txt")" = "$(readlink -f "$ck")" ] || die "$sel/checkpoint.txt ≠ $ck"
    until pick_gpu; do log "GPU1·2 여유 없음 또는 CARLA 실행 중 → 5 분 뒤 다시 ($arm s$s)"; sleep 300; [ -f "$STOP" ] && die "STOP"; done
    mkdir -p "$out"
    declare -A n0=()
    for tl in $(train_logs); do n0[$tl]=$(wc -l < "$tl"); done
    echo "{\"arm\": \"$arm\", \"seed\": $s, \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$ck\", \"purpose\": \"box_vs_splat_record\", \"gpu\": $GPU, \"shared_with_training\": $SHARED, \"out\": \"$out\"}" >> "$R/val_use.jsonl"
    lf=$out/dump_$(date +%m%d_%H%M).log
    log "[$arm s$s] val 기록 GPU$GPU (학습과 공유=$SHARED) → $out"
    CUDA_VISIBLE_DEVICES=$GPU HIPAD_DAF_DETERMINISTIC=1 $PY tools/val_splat_record.py dump "$(test_cfg "$arm")" "$ck" --out "$out" > "$lf" 2>&1 \
        || die "val 기록 실패: $lf"
    [ -f "$out/dump.pt" ] || die "dump.pt 없음: $out"
    log "[$arm s$s] val 기록 완료: $(tail -1 "$lf")"
    if [ "$SHARED" = 1 ]; then
        for tl in "${!n0[@]}"; do
            local b=${n0[$tl]} e; e=$(wc -l < "$tl")
            log "[$arm s$s] 공유 중 학습 속도 $tl: 직전 $(avg_time "$tl" $((b > 50 ? b - 50 : 0)) "$b") s/iter → 기록 중 $(avg_time "$tl" "$b" "$e") s/iter (괄호 = 기록 수)"
        done
    fi
}
run_eval() {
    local arm=$1 s=$2 o; o=$(cout "$arm" "$s")
    CUDA_VISIBLE_DEVICES="" $PY tools/val_splat_record.py eval "$(test_cfg "$arm")" "$(ckpt "$arm" "$s")" --out "$(rdir "$arm" "$s")" \
        --selection "$o/splat_rescore_trainsel/selection.json" --chain_results "$o/results.pkl" --chain_planning "$o/planning_nusc.json" \
        > "$(rdir "$arm" "$s")/eval.log" 2>&1 || die "eval 실패(검사 불일치 포함): $(rdir "$arm" "$s")/eval.log"
    log "[$arm s$s] val 이득: $($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print('상자', d['box'], '선택 splat', d['splat_sel'], '이득', d['gain'], '검사', d['check']['PASS'])" "$(rdir "$arm" "$s")/val_record.json")"
}

log "=== 대기 시작 (조건: 시드 체크포인트 + train 선택 → val 기록; 체인 val 평가 → eval) ==="
while :; do
    [ -f "$STOP" ] && die "STOP 파일"
    left=0
    for arm in $ARMS; do for s in $SEEDS; do
        out=$(rdir "$arm" "$s"); o=$(cout "$arm" "$s")
        [ -f "$out/val_record.json" ] && continue
        left=$((left + 1))
        if [ ! -f "$out/dump.pt" ]; then
            [ -f "$(ckpt "$arm" "$s")" ] && [ -f "$o/splat_rescore_trainsel/cfg_options.txt" ] && [ -f "$o/splat_rescore_trainsel/checkpoint.txt" ] \
                && run_dump "$arm" "$s"
        fi
        [ -f "$out/dump.pt" ] && [ -f "$o/planning_nusc.json" ] && [ -f "$o/results.pkl" ] && [ -f "$o/metrics_summary.json" ] && run_eval "$arm" "$s"
    done; done
    [ $left = 0 ] && break
    sleep 300
done

log "=== val 기록 6 개 완료 → CPU 분석 ==="
TS() { for s in $SEEDS; do echo "$(cout "$1" "$s")/splat_rescore_trainsel"; done; }
arg() { echo "$1,$(test_cfg "$1"),$(TS "$1" | paste -sd,)"; }
[ -f "$R/auroc.json" ] || CUDA_VISIBLE_DEVICES="" $PY tools/val_splat_record.py auroc --arm "$(arg lang)" --arm "$(arg base_dn)" --out "$R/auroc.json" \
    > "$R/auroc.log" 2>&1 || die "auroc 실패: $R/auroc.log"
log "train 부분집합 AUROC 차(lang − base_dn): $($PY -c "import json; d=json.load(open('$R/auroc.json')); print(round(d['d_auroc'],4), [round(x,4) for x in d['ci95']], {k: round(v['mean_auroc'],4) for k, v in d['arms'].items()})")"
for arm in $ARMS; do   # 보고용(판정에 쓰지 않음). 선택이 box 인 시드가 있으면 도구 정의상 돌 수 없어 그 사실을 기록한다.
    [ -f "$R/gate_$arm/gate.json" ] && continue
    CUDA_VISIBLE_DEVICES="" $PY tools/teacher_world_model/gate_future_rescore.py --out "$R/gate_$arm" --config "$(test_cfg "$arm")" \
        --dumps $(TS "$arm") > "$R/gate_$arm.log" 2>&1 || log "[$arm] gate_future_rescore 미완(보고용): $(tail -1 "$R/gate_$arm.log")"
done
V() { for s in $SEEDS; do echo "$(rdir "$1" "$s")/val_record.json"; done; }
CUDA_VISIBLE_DEVICES="" $PY tools/val_splat_record.py judge --out "$R/judge.json" \
    --lang_val $(V lang) --base_val $(V base_dn) \
    --lang_train $(TS lang | sed 's|$|/selection.json|') --base_train $(TS base_dn | sed 's|$|/selection.json|') > "$R/judge.log" 2>&1 || die "judge 실패"
log "판정: $($PY -c "import json; d=json.load(open('$R/judge.json')); print('주 지표', d['primary'], {k: (v['verdict'], round(v['col_pct']['delta'],5), v['col_pct']['k_pairs'], round(v['L2']['delta'],5)) for k, v in d.items() if isinstance(v, dict)})")"
log "=== 완료 ($R/judge.json) ==="
