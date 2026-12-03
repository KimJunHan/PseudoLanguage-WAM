#!/bin/bash
# 수정(2026-12-03): ablation A2(사용자 "ablation 3번도 진행하자" + "(가) 전체 1단계부터 다시학습 진행하자") — 배포 nuScenes 언어+DN 체인
#   scripts/nuscenes/dn_final_chain_20261127.run_1127_2035.sh 의 사본. 바뀐 것(모두 '# 수정:' 표시): 기록 폴더, 갈래 ablinfold(설정 = configs/nuscenes/dn_final/abl_infold,
#   in-fold 학습 캐시 data/nuscenes/laq_cache_infold_20261203), 시작 전 in-fold 캐시 생성·val OOF 링크 단계, GPU 0/2/3(GPU1 금지), 포트 +300,
#   GPU 수 2 고정(배포와 같은 누적), 시드 0. 학습·EMA·MCMC·선택·평가 단계와 인자는 원본 그대로. 문서 docs/ablation_teacher_2fold_20261203.md §7.
# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습 지금 시작하자"(11-27) — 새 파일. 설계 docs/nusc_dn_final_20261127.md.
#   실행은 사본으로(실행 중 스크립트 편집 금지 규칙): cp 이 파일 → *.run_<시각>.sh 로 띄운다.
#   갈래(ARMS, 기본 "lang base_dn"; base_nodn 은 사용자 확인 뒤 ARMS 에 넣는다) 마다 LaQ-AD 최종 체인과 같은 순서:
#     1단계(GPU N1 ∈ {2,1}, 누적 4/N1) → EMA 변환 → 링크 → 2단계(GPU N2 ∈ {2,1}, 누적 6/N2) → EMA → 링크
#     → MCMC 정답(2단계 EMA 로 train 덤프 + gen_mcmc_targets v2.3 같은 인자) → MCMC SFT 시드 0·1·2(1 GPU 씩, 시드 0 먼저)
#     → 시드마다 train(scene_stride 4) splat rescore 선택 → val 결정적 평가 1회 + 계획 평가 → 3 시드 요약.
#   언어 갈래의 SFT 학습이 끝나면 그 평가는 뒤에서 돌고 다음 갈래(base_dn) 1단계를 바로 시작한다(우선순위: lang 시드 0 val → 시드 1·2 → base_dn).
#   단계마다 먼저 스모크(optimizer step 2, 손실 유한·체크포인트·EMA 저장·최대 메모리).
#   GPU: GPU3(주)·GPU0(빈 메모리만) 만 쓴다. GPU1·GPU2(B2D 폐쇄루프)는 쓰지 않는다. 띄우기 전 여유 ≥ 필요 + 10 GB(최근 10 분 안에 띄운 우리 작업 예약분 뺌).
#   보호: B2D 폴드 A/B 로그(results/b2d_closedloop_220_20261124, evaluation/b2d_grpo_full_s0_b2d220_fold{A,B})에 VK_ERROR_DEVICE_LOST 가
#     새로 나오면 우리 작업을 모두 끝내고 멈춘다(scripts/nuscenes/dn_gate_run_20261126.run.sh 의 보호를 옮김; 개수 비교라 같은 파일 안 새 줄도 잡음).
#     STOP 파일(results/nusc_dn_final_20261127/STOP)도 같다. 다시 실행하면 끝난 단계는 넘어가고 멈춘 단계는 저장 지점에서 이어 간다.
#   수치 문제(NaN/Inf)·EMA 재개 오류는 재시도하지 않고 멈춘다. 건너뛰기·무시 없음. val 은 시드마다 최종 1회(val_use.jsonl 기록).
#   환경 변수: N1(1단계 GPU 수 고정, 없으면 시작 때 빈 GPU 수), ARMS, SEEDS(기본 "0 1 2"), MAX_RETRY(기본 2)
set -u
set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export HIPAD_ALLOW_GPU0=1 PLAN_SCORER_ALLOW_GPU=3   # 도구들의 GPU 검사: GPU0 = 공용 허용 표시, GPU3 = 덤프 허용 표시(사용자 승인 배정)
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
PY=$PYB/python
R=results/nusc_ablinfold_20261203   # 수정: ablation A2 기록 폴더
LOG=$R/run.log
STOP=$R/STOP
mkdir -p "$R" "$R/claims"
D=configs/nuscenes/dn_final
ARMS=${ARMS:-"ablinfold"}   # 수정: ablation A2
SEEDS=${SEEDS:-"0"}   # 수정: ablation A2 시드 0 먼저
MAX_RETRY=${MAX_RETRY:-2}
GPUS_OK="3 2 0"   # 수정: ablation A2 — GPU 0/2/3(여유 메모리만), GPU1 금지
MARGIN=10
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
NUMPAT="FloatingPointError|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"
NEED1=40; NEED2=30; NEED3=30; NEEDE=30    # GB (1단계 스모크 실측 35.5 GB/rank + 여유; 띄울 때 추가 여유 MARGIN 10 GB)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; kill_active; exit 1; }
exec 7>"$R/.chain.lock"; flock -n 7 || { echo "이미 실행 중($R/.chain.lock)"; exit 1; }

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
    [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 우리 작업(GPU0·GPU3) 정리 후 중지"; return 4; }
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
free_list() {   # free_list <필요 GB> → 조건 맞는 GPU(우선순위 3 0)
    local g f out=()
    for g in $GPUS_OK; do f=$(gpu_free_mib "$g") || continue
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

# ---------------------------------------------------------------- 갈래 정의
arm_setup() {
    ARM=$1
    case $ARM in
        lang)      C1B=$D/lang/stage1/train_ddp;      C2B=$D/lang/stage2/train_ddp;      C3=$D/lang/mcmc_sft/sft_mcmc.py
                   TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py; TAG=lang ;;
        base_dn)   C1B=$D/base/stage1/train_dn_ddp;   C2B=$D/base/stage2/train_dn_ddp;   C3=$D/base/mcmc_sft/sft_mcmc_dn.py
                   TEST=$D/base/stage2/test.py; TAG=base_dn ;;
        base_nodn) C1B=$D/base/stage1/train_nodn_ddp; C2B=$D/base/stage2/train_nodn_ddp; C3=$D/base/mcmc_sft/sft_mcmc_nodn.py
                   TEST=$D/base/stage2/test.py; TAG=base_nodn ;;
        ablinfold) C1B=configs/nuscenes/dn_final/abl_infold/stage1_train_ddp; C2B=configs/nuscenes/dn_final/abl_infold/stage2_train_ddp   # 수정: ablation A2
                   C3=configs/nuscenes/dn_final/abl_infold/sft_mcmc.py; TEST=configs/nuscenes/dn_final/abl_infold/test_e3_nuim.py; TAG=ablinfold ;;
        *) die "알 수 없는 갈래 $ARM" ;;
    esac
    S1P=hipad_nusc_dnfinal_${TAG}_stage1_ddp; S2P=hipad_nusc_dnfinal_${TAG}_stage2_ddp; S3=hipad_nusc_dnfinal_${TAG}_stage3_sft_mcmc
    FIN1=results/hipad_nusc_dnfinal_${TAG}_stage1_final_ema.pth; FIN2=results/hipad_nusc_dnfinal_${TAG}_stage2_final_ema.pth
    TGT=results/mcmc_sft/dnfinal_${TAG}_v23
    if [ "$TAG" = ablinfold ]; then   # 수정: ablation A2 — config 안 경로 이름(hipad_nusc_ablinfold_*, mcmc_sft/ablinfold_v23)
        S1P=hipad_nusc_ablinfold_stage1_ddp; S2P=hipad_nusc_ablinfold_stage2_ddp; S3=hipad_nusc_ablinfold_stage3_sft_mcmc
        FIN1=results/hipad_nusc_ablinfold_stage1_final_ema.pth; FIN2=results/hipad_nusc_ablinfold_stage2_final_ema.pth; TGT=results/mcmc_sft/ablinfold_v23
        grep -q "laq_cache_infold_20261203" "$TEST" "${C1B}2.py" "${C2B}2.py" "$C3" || die "abl_infold config 캐시 경로 아님"
    fi
    # 설정 파일 안의 경로와 체인의 경로가 같은지(오타로 다른 체크포인트를 읽지 않게)
    grep -q "./$FIN1" "${C2B}2.py" || die "${C2B}2.py load_from ≠ $FIN1"   # 수정: ablation A2 — 덤프 config(작은따옴표, ddp2 만)
    grep -q "./$FIN2" "$C3" || die "$C3 load_from ≠ $FIN2"
    grep -q "$TGT/targets_mcmc.npz" "$C3" || die "$C3 정답 경로 ≠ $TGT"
}

run_stage1_2() {   # 1단계 → 2단계 → MCMC 정답 → SFT 스모크
    local SM=$R/smoke_$TAG l k
    mkdir -p "$SM"
    if [ -f "$R/${TAG}_n1" ]; then N1=$(cat "$R/${TAG}_n1"); else
        if [ -n "${N1_FORCE:-}" ] && [ "$ARM" = ablinfold ]; then N1=$N1_FORCE; else   # 수정: ablation A2 (N1_FORCE=2)
            read -r -a l <<< "$(free_list "$NEED1")"; k=${#l[@]}
            if [ $k -ge 2 ]; then N1=2; elif [ $k -ge 1 ]; then N1=1; else wait_gpus 1 "$NEED1"; N1=1; fi
        fi
        echo "$N1" > "$R/${TAG}_n1"
    fi
    local G1=$((4 / N1)); local IT1=$((43900 * G1)); local S1=$S1P$N1; local C1=$C1B$N1.py
    log "[$TAG] 1단계 판: GPU $N1장 × batch 16 × 누적 $G1 = 64, $IT1 iter ($C1)"
    [ -f "results/$S1/iter_$IT1.pth" ] || smoke_train "$C1" "$SM/s1_ddp$N1" "$N1" "$NEED1" 30111 "$G1"
    train "$C1" "results/$S1" "$N1" "$NEED1" 30121 "$IT1"
    ema_convert "results/$S1" "$IT1" "$C1"
    link_final "$FIN1" "results/$S1" "$IT1"

    [ "$TAG" = ablinfold ] && [ ! -f "$R/${TAG}_n2" ] && echo 2 > "$R/${TAG}_n2"   # 수정: ablation A2 — 배포와 같은 GPU 2장(누적 3)
    if [ -f "$R/${TAG}_n2" ]; then N2=$(cat "$R/${TAG}_n2"); else
        read -r -a l <<< "$(free_list "$NEED2")"; k=${#l[@]}
        if [ $k -ge 2 ]; then N2=2; elif [ $k -ge 1 ]; then N2=1; else wait_gpus 1 "$NEED2"; N2=1; fi
        echo "$N2" > "$R/${TAG}_n2"
    fi
    local G2=$((6 / N2)); local IT2=$((35160 * G2 / 6)); local S2=$S2P$N2; local C2=$C2B$N2.py
    log "[$TAG] 2단계 판: GPU $N2장 × batch 8 × 누적 $G2 = 48, $IT2 iter ($C2)"
    [ -f "results/$S2/iter_$IT2.pth" ] || smoke_train "$C2" "$SM/s2_ddp$N2" "$N2" "$NEED2" 30131 "$G2"
    train "$C2" "results/$S2" "$N2" "$NEED2" 30141 "$IT2"
    ema_convert "results/$S2" "$IT2" "$C2"
    link_final "$FIN2" "results/$S2" "$IT2"
    local CK2=results/$S2/iter_${IT2}_ema.pth

    local DUMP=results/${S2}_ema_plan_scorer/dump_train
    if [ ! -f "$TGT/targets_mcmc.npz" ]; then
        mkdir -p "$(dirname "$DUMP")" results/mcmc_sft
        wait_gpus 1 "$NEEDE"
        log "[$TAG] train 덤프(2단계 EMA, $TEST) GPU[$GPUS]"
        bg "$GPUS" "$NEEDE" "$(dirname "$DUMP")/dump_train.log" $PY tools/plan_scorer/dump_plan_feats.py "$TEST" "$CK2" --split train --out "$DUMP" --workers 8
        watch "$BGPID" || die "train 덤프 실패($(dirname "$DUMP")/dump_train.log)"
        local INFO; INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
        CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
            --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
            --no_reverse_m 0.05 > results/mcmc_sft/gen_dnfinal_${TAG}_v23.log 2>&1 || die "정답 생성 실패(results/mcmc_sft/gen_dnfinal_${TAG}_v23.log)"
        [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
    fi
    log "[$TAG] MCMC 정답: $TGT/targets_mcmc.npz"
    smoke_train "$C3" "$SM/s3" 1 "$NEED3" 30151 6 load_from="$FIN2"
}

IT3=7032
seed_pipeline() {   # 시드 하나 = 하위 셸: SFT 학습 → EMA → train 선택 → val 1회 → 계획 평가
    local s=$1 wd=results/${S3}_s$1 out=results/eval_${S3}_s$1_ema_det_sel
    local ck=$wd/iter_${IT3}_ema.pth sel=$out/splat_rescore_trainsel
    ( ACTIVE=(); LOG=$R/${TAG}_seed$s.log
      train "$C3" "$wd" 1 "$NEED3" 0 "$IT3" --seed "$s"
      ema_convert "$wd" "$IT3" "$C3"
      touch "$wd/SFT_DONE"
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
      $PY - "$out" "$TAG" "$s" <<'PYEOF' | tee -a "$R/run.log"
import json, sys
out, tag, s = sys.argv[1:]
d = json.load(open(f"{out}/metrics_summary.json")); p = json.load(open(f"{out}/planning_nusc.json"))
print(f"[{tag}] 시드 {s} val: mAP {d['mean_ap']:.4f} NDS {d['nd_score']:.4f} | L2 avg {p['L2']['avg']:.4f} 충돌 avg {p['obj_box_col']['avg']:.4f}"
      f" (지도 mAP·AMOTA 는 {out}/eval_*.log 마지막 지표 줄)")
PYEOF
      log "[$TAG] 시드 $s 최종 평가 완료: $out" ) 7>&-
}

summary() {
    local SUM=results/${S3}_3seed_det_sel_summary.txt
    $PY - "$S3" "$SEEDS" "$TAG" > "$SUM" <<'PYEOF' || die "요약 실패"
import ast, glob, json, re, sys, numpy as np
S3, seeds, tag = sys.argv[1], sys.argv[2].split(), sys.argv[3]
def last_metrics(out):
    logs = sorted(glob.glob(f"{out}/eval_*.log"))
    for l in reversed(open(logs[-1]).read().splitlines()):
        if l.startswith("{'mAP'"):
            # 평가 기록의 지표 dict 줄(파이썬 리터럴). nan/inf 는 문자열로 바꿔 literal_eval 로만 읽는다(코드 실행 없음)
            return {k: (float(v) if isinstance(v, str) else v) for k, v in
                    ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", l)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")
O = [f"results/eval_{S3}_s{s}_ema_det_sel" for s in seeds]
P = [json.load(open(f"{o}/planning_nusc.json")) for o in O]
M = [last_metrics(o) for o in O]
print(f"{S3} ({tag}) 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore, val 시드당 1회")
tgt = {"mAP": .4290, "NDS": .5467, "mAP_normal": .5729, "tracking/amota": .4241}
ref = {"mAP": .4248, "NDS": .5339, "mAP_normal": .5548, "tracking/amota": .4022}
for k in ("mAP", "NDS", "mAP_normal", "tracking/amota", "tracking_raw/amota", "mATE", "mAVE"):
    v = np.array([m[k] for m in M])
    extra = f"  목표 {tgt[k]:.4f}({'넘음' if v.mean() > tgt[k] else '못 넘음'}) 언어 최종 {ref[k]:.4f}" if k in tgt else ""
    print(f"{k:20s} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}{extra}")
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}")
print("언어 최종 계획(비교): L2 avg 0.4911 · 충돌 avg 0.041 % (results/eval_prevfinal_m{0,1,2}_ema_det_sel)")
PYEOF
    cat "$SUM" | tee -a "$LOG"
}

# ---------------------------------------------------------------- 시작
log "=== nuScenes DN 최종 체인 시작 ARMS=[$ARMS] SEEDS=[$SEEDS] (DEVICE_LOST 기준 $DL0, GPU $GPUS_OK) ==="
CUDA_VISIBLE_DEVICES="" $PY tools/verify_dn/check_dn_final_configs.py >> "$LOG" 2>&1 || die "config 대조 실패(tools/verify_dn/check_dn_final_configs.py)"
for f in tools/train.py tools/test.py tools/ema_to_ckpt.py tools/plan_scorer/dump_plan_feats.py tools/mcmc_sft/gen_mcmc_targets.py \
         tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/det_dn_register.py \
         ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
log "CPU 검사(config 대조·파일) 통과"

# 수정: ablation A2 — in-fold 학습 캐시 생성(교사 A → train.A, B → train.B; 배포 캐시와 같은 추출 경로·배치 16·fwd 4) → 검사 → val OOF 링크
NEEDC=40
CACHE_NEW=data/nuscenes/laq_cache_infold_20261203
cache_done() { [ -f "$CACHE_NEW/_index/teacher_$1.jsonl" ] && [ "$(grep -c . "$CACHE_NEW/_index/teacher_$1.jsonl")" = "$2" ]; }
if [ ! -f "$R/CACHE_OK" ]; then
    cp=()
    for T in A B; do
        case $T in A) NT=14062 ;; B) NT=14068 ;; esac
        cache_done $T $NT && { log "in-fold 캐시 $T 완료됨"; continue; }
        wait_gpus 1 "$NEEDC"
        log "in-fold 캐시 생성 교사 $T GPU[$GPUS]"
        bg "$GPUS" "$NEEDC" "$R/cache_infold_$T.$(date +%m%d_%H%M).log" $PY tools/ablation_teacher_2fold/extract_teacher_cache_infold.py --teacher $T \
            --model /home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_fold${T}_qa --assign infold --data_dir data/vla_teacher/v2 --batch 16 --fwd_batch 4
        cp+=("$BGPID"); sleep 600
    done
    [ ${#cp[@]} -gt 0 ] && { watch "${cp[@]}" || die "in-fold 캐시 생성 실패($R/cache_infold_*.log)"; }
    cache_done A 14062 && cache_done B 14068 || die "in-fold 캐시 개수 불일치"
    CUDA_VISIBLE_DEVICES="" $PY tools/ablation_teacher_2fold/extract_teacher_cache_infold.py --verify --assign infold --out_root /home1/irteam/data-vol1/src/HiP-AD/$CACHE_NEW \
        --data_dir data/vla_teacher/v2 >> "$LOG" 2>&1 || die "in-fold 캐시 verify 실패"
    $PY tools/ablation_teacher_2fold/link_val_oof.py >> "$LOG" 2>&1 || die "val OOF 링크 실패"
    touch "$R/CACHE_OK"; log "in-fold 캐시 완료·검사·val 링크"
fi

BGEVAL=()
for a in $ARMS; do
    guard || { kill_all_ours; exit 3; }
    arm_setup "$a"
    log "=== 갈래 $TAG 시작 ==="
    run_stage1_2
    pids=()
    for s in $SEEDS; do
        seed_pipeline "$s" & pids+=($!)
        log "[$TAG] 시드 $s 하위 셸 $! (기록 $R/${TAG}_seed$s.log)"; sleep 180
    done
    # 이 갈래 SFT 학습이 모두 끝나면 다음 갈래 1단계로(평가는 뒤에서 계속). 하위 셸 실패는 아래 wait 에서 잡는다.
    while :; do
        done_n=0; for s in $SEEDS; do [ -f "results/${S3}_s$s/SFT_DONE" ] && done_n=$((done_n + 1)); done
        alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $done_n -eq $(echo $SEEDS | wc -w) ] && break
        [ $alive = 0 ] && break
        sleep 120; guard || { kill_all_ours; exit 3; }
    done
    ( rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
      if [ $rc = 0 ]; then arm_setup "$a"; summary; log "=== 갈래 $a 완료 ==="; else log "[중단] 갈래 $a 시드 하위 셸 실패($R/${a}_seed*.log)"; touch "$R/FAILED_$a"; fi ) &
    BGEVAL+=($!)
    for s in $SEEDS; do [ -f "results/${S3}_s$s/SFT_DONE" ] || { wait "${BGEVAL[-1]}"; die "갈래 $TAG SFT 실패 — 다음 갈래로 넘어가지 않음"; }; done
done
rc=0; for p in "${BGEVAL[@]}"; do wait "$p" || rc=1; done
ls "$R"/FAILED_* > /dev/null 2>&1 && die "실패한 갈래가 있다: $(ls "$R"/FAILED_*)"
log "=== 전체 완료 (val 사용 기록 $R/val_use.jsonl) ==="
