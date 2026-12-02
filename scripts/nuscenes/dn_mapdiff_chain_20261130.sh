#!/bin/bash
# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 설계·사전 등록 docs/nusc_dn_mapdiff_20261130.md.
#   실행은 사본으로(실행 중 스크립트 편집 금지 규칙): cp 이 파일 → *.run_<시각>.sh 로 띄운다.
#   언어 + DN 최종 1단계 EMA(results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth — 언어 체인이 만드는 링크)가 생기면 두 갈래를 나란히:
#     T(처리) = 정제기 + 교사 미세 조정 6 에폭 → 2단계(정제기 포함) → MCMC 정답 → SFT 시드 0·1·2 → 시드마다 train splat 선택 → val 1 회
#     C(대조) = 같은 미세 조정(정제기 없음) → 같은 레시피.
#   모든 단계 1 GPU(ddp1 판, T·C 같은 판). 단계마다 먼저 스모크(optimizer step 2, 손실 유한·체크포인트·EMA). T 는 그 전에 GPU 시험
#   (tools/verify_mapdiff/test_dn_mapdiff_gpu.py, 실패하면 학습하지 않음). 끝나면 판정 도구(tools/nusc_map_diffusion/decide_dn_mapdiff.py).
#
# [GPU — 학습과 절대 같이 쓰지 않음] GPU g 를 잡는 조건(모두):
#   (1) g 위에 연산 프로세스가 하나도 없다(nvidia-smi compute-apps, 다른 사람·다른 체인 포함),
#   (2) g 를 쓸 수 있는 실행 중 체인이 끝났다: GPU0·3 ← 언어 체인(.run_1127_2035.sh) 프로세스 종료,
#       GPU1·2 ← base_dn 체인(.run_1130_0821_base_dn.sh)과 splat val 기록 대기(.run_1130_0912.sh) 모두 종료
#       (두 체인의 GPU 검사는 메모리 여유 기준이라, 살아 있으면 우리 작업 위에 나중에 올라올 수 있다 → 끝날 때까지 쓰지 않는다),
#   (3) CarlaUE4 가 떠 있지 않다(VK_ERROR_DEVICE_LOST 방지),
#   (4) 우리 다른 작업이 잡고 있지 않다(claims, 잡기·띄우기는 flock 하나 안에서).
#   덤프(tools/plan_scorer/dump_plan_feats.py)는 그 도구의 GPU 규칙상 GPU 0·1·3 만.
# [보호] STOP 파일(results/nusc_dn_mapdiff_20261130/STOP), B2D 로그 새 VK_ERROR_DEVICE_LOST → 우리 작업 정리 후 멈춤.
#   수치 문제(NaN/Inf)·EMA 재개 오류는 재시도하지 않고 멈춘다. 건너뛰기·무시 없음. val 은 시드마다 최종 1 회(val_use.jsonl 기록).
#   다시 실행하면 끝난 단계는 넘어가고 멈춘 단계는 저장 지점에서 이어 간다.
set -u
set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export HIPAD_ALLOW_GPU0=1 PLAN_SCORER_ALLOW_GPU=3   # 도구 쪽 GPU 검사 표시(실제 GPU 선택은 아래 gpu_ok 가 함; GPU0·3 은 언어 체인이 끝난 뒤에만)
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
PY=$PYB/python
R=results/nusc_dn_mapdiff_20261130
LOG=$R/run.log
STOP=$R/STOP
mkdir -p "$R" "$R/claims"
D=configs/nuscenes/dn_final/lang_mapdiff
FIN1_LD=results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth
SEEDS=${SEEDS:-"0 1 2"}
ARMS=${ARMS:-"T C"}
MAX_RETRY=${MAX_RETRY:-2}
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
NUMPAT="FloatingPointError|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"
LANG_PAT="dn_final_chain_20261127.run_1127_2035.sh"
BASE_PAT="dn_final_chain_20261127.run_1130_0821_base_dn.sh"
SPLAT_PAT="splat_lang_gain_val_record_20261130.run_1130_0912.sh"
IT1=10536; IT2=35160; IT3=7032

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
kill_all_ours() {
    local f p
    for f in "$R"/claims/gpu*; do [ -f "$f" ] || continue; p=${f##*.}; kill -TERM -- -"$p" 2>/dev/null; done
    sleep 20
    for f in "$R"/claims/gpu*; do [ -f "$f" ] || continue; p=${f##*.}; kill -KILL -- -"$p" 2>/dev/null; done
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
watch() {   # watch <pid...>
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

# ---------------------------------------------------------------- GPU 판단(학습과 공유 없음)
chain_alive() { pgrep -f "$1" > /dev/null; }
gpu_owner_done() {   # gpu_owner_done <g>: 그 GPU 를 쓸 수 있는 실행 중 체인이 모두 끝났나
    case $1 in
        0|3) ! chain_alive "$LANG_PAT" ;;
        1|2) ! chain_alive "$BASE_PAT" && ! chain_alive "$SPLAT_PAT" ;;
        *) return 1 ;;
    esac
}
gpu_busy_by_apps() {   # 연산 프로세스 수
    local uuid; uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader | head -1)
    nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$uuid"
}
gpu_claimed() {
    local f p; for f in "$R"/claims/gpu"$1".*; do [ -f "$f" ] || continue; p=${f##*.}
        if kill -0 "$p" 2>/dev/null; then return 0; else rm -f "$f"; fi; done
    return 1
}
gpu_ok() {
    gpu_owner_done "$1" || return 1
    pgrep -f CarlaUE4 > /dev/null && return 1
    gpu_claimed "$1" && return 1
    [ "$(gpu_busy_by_apps "$1")" = 0 ] || return 1
    local f; f=$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$f" -ge 100000 ] || return 1    # 빈 GPU 확인(연산 프로세스 0 인데 메모리가 잡혀 있으면 쓰지 않음)
    return 0
}
run_gpu() {   # run_gpu <허용 GPU 목록> <logfile> <명령...> → GPU 하나를 독점으로 잡아 띄움(BGPID, GPU)
    local okl=$1 lf=$2; shift 2
    local g n=0
    while :; do
        guard || { kill_all_ours; exit 3; }
        exec 8>"$R/.gpu.lock"; flock 8
        for g in $okl; do
            if gpu_ok "$g"; then
                CUDA_VISIBLE_DEVICES=$g setsid "$@" > "$lf" 2>&1 < /dev/null 7>&- 8>&- &
                BGPID=$!; ACTIVE+=("$BGPID"); GPU=$g
                echo "$(date +%s) $lf" > "$R/claims/gpu$g.$BGPID"
                flock -u 8; exec 8>&-
                return 0
            fi
        done
        flock -u 8; exec 8>&-
        [ $((n % 6)) = 0 ] && log "빈 GPU 없음(허용 [$okl]; 조건 = 연산 프로세스 0·해당 체인 종료·CARLA 없음) → 5 분 뒤 다시 ($lf)"
        n=$((n + 1)); sleep 300
    done
}

# ---------------------------------------------------------------- 학습·변환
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
train() {   # train <cfg> <wd> <max_iter> [추가 인자...]
    local cfg=$1 wd=$2 mx=$3; shift 3
    local extra=("$@") try=0 rc rs tlog
    mkdir -p "$wd"
    while :; do
        [ -f "$wd/iter_$mx.pth" ] && [ -f "$wd/ema_iter_$mx.pth" ] && { log "학습 완료 $wd"; return 0; }
        local args=(--no-validate --work-dir "$wd" --seed 0)
        rs=$(resume_ckpt "$wd"); [ -n "$rs" ] && args+=(--resume-from "$rs")
        [ ${#extra[@]} -gt 0 ] && args+=("${extra[@]}")
        tlog="$wd/train_stdout_$(date +%m%d_%H%M)_try$try.log"
        run_gpu "0 1 2 3" "$tlog" $PY tools/train.py "$cfg" "${args[@]}"
        log "TRAIN $cfg → $wd GPU[$GPU] (재개=${rs:-없음}, 시도 $try/$MAX_RETRY)"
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
det_check() {   # CPU 에서 결정적 확장 import 확인(GPU 를 잡지 않음)
    HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" $PY - <<'PYEOF' >> "$LOG" 2>&1 || die "HIPAD_DAF_DETERMINISTIC=1 확인 실패"
import os, sys
sys.path.insert(0, ".")
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1")
PYEOF
}
smoke_train() {   # smoke_train <cfg> <wd> <G> [cfg-options...]
    local cfg=$1 wd=$2 g=$3; shift 3
    local it=$((2 * g))
    [ -f "$wd/SMOKE_OK" ] && return 0
    rm -rf "$wd"; mkdir -p "$wd"   # 스모크 폴더만(실험 기록 아님)
    local opts=(--cfg-options runner.max_iters=$it checkpoint_config.interval=$it log_config.interval=1 "$@")
    run_gpu "0 1 2 3" "$wd/stdout.log" $PY tools/train.py "$cfg" --no-validate --work-dir "$wd" --seed 0 "${opts[@]}"
    log "스모크 $cfg GPU[$GPU] $it iter(optimizer step 2)"
    watch "$BGPID" || die "스모크 실패: $wd/stdout.log"
    [ -f "$wd/iter_$it.pth" ] && [ -f "$wd/ema_iter_$it.pth" ] || die "스모크 체크포인트/EMA 없음: $wd"
    $PY - "$wd" "$it" "$NREF" >> "$LOG" 2>&1 <<'PYEOF' || die "스모크 손실 검사 실패: $wd"
import glob, json, math, sys
wd, it = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for f in glob.glob(f"{wd}/*.log.json") for l in open(f) if '"mode": "train"' in l]
assert len(rows) >= it, (len(rows), it)
for r in rows:
    for k, v in r.items():
        if "loss" in k and isinstance(v, (int, float)):
            assert math.isfinite(v), (k, v, r["iter"])
ref = sorted({k for r in rows for k in r if k.startswith("map_refine_loss")})
assert len(ref) == int(sys.argv[3]), f"정제기 손실 키 {len(ref)} ≠ 기대 {sys.argv[3]}: {ref}"
print(f"[OK] 스모크 {wd}: train 기록 {len(rows)}, 손실 유한, 정제기 손실 키 {len(ref)}, 최대 메모리 {max(r.get('memory', 0) for r in rows)} MiB, loss {rows[-1].get('loss')}")
PYEOF
    touch "$wd/SMOKE_OK"
    log "$(grep "\[OK\] 스모크 $wd" "$LOG" | tail -1)"
}

# ---------------------------------------------------------------- 갈래 정의
arm_setup() {
    ARM=$1
    case $ARM in
        T) C1=$D/stage1/ft_refiner_ddp1.py; C2=$D/stage2/train_refiner_ddp1.py; C3=$D/mcmc_sft/sft_refiner.py
           TEST=$D/test_refiner.py; TAG=mapdiff; NREF=6 ;;
        C) C1=$D/stage1/ft_control_ddp1.py; C2=$D/stage2/train_control_ddp1.py; C3=$D/mcmc_sft/sft_control.py
           TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py; TAG=ftctl; NREF=0 ;;
        *) die "알 수 없는 갈래 $ARM" ;;
    esac
    S1=results/hipad_nusc_dnfinal_lang_${TAG}_stage1_ddp1; S2=results/hipad_nusc_dnfinal_lang_${TAG}_stage2_ddp1
    S3=hipad_nusc_dnfinal_lang_${TAG}_stage3_sft_mcmc
    FIN1=results/hipad_nusc_dnfinal_lang_${TAG}_stage1_final_ema.pth; FIN2=results/hipad_nusc_dnfinal_lang_${TAG}_stage2_final_ema.pth
    TGT=results/mcmc_sft/dnfinal_lang_${TAG}_v23
    grep -q "\"./$FIN1\"" "$C2" || die "$C2 load_from ≠ $FIN1"
    grep -q "\"./$FIN2\"" "$C3" || die "$C3 load_from ≠ $FIN2"
    grep -q "$TGT/targets_mcmc.npz" "$C3" || die "$C3 정답 경로 ≠ $TGT"
}

seed_pipeline() {   # 하위 셸: SFT → EMA → train splat 선택 → val 1 회 → 계획 평가
    local s=$1 wd=results/${S3}_s$1 out=results/eval_${S3}_s$1_ema_det_sel
    local ck=$wd/iter_${IT3}_ema.pth sel=$out/splat_rescore_trainsel
    ( ACTIVE=(); LOG=$R/${TAG}_seed$s.log
      train "$C3" "$wd" "$IT3" --seed "$s"
      ema_convert "$wd" "$IT3" "$C3"
      touch "$wd/SFT_DONE"
      mkdir -p "$out"
      det_check
      if [ ! -f "$sel/cfg_options.txt" ]; then
          run_gpu "0 1 2 3" "$out.splat_sel_dump.log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/select_splat_rescore.py dump "$TEST" "$ck" \
              --out "$sel" --scene_stride 4 --cfg-options "$BOX"
          log "[$TAG] 시드 $s splat 선택 train 기록(scene_stride 4) GPU[$GPU]"
          watch "$BGPID" || die "splat 선택 train 기록 실패: $out.splat_sel_dump.log"
          CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$ck" \
              > "$out.splat_sel.log" 2>&1 || die "splat 선택 실패: $out.splat_sel.log"
      fi
      read -r -a SELOPT < "$sel/cfg_options.txt"
      log "[$TAG] 시드 $s rescore 설정(train 선택): ${SELOPT[*]}"
      if [ ! -f "$out/metrics_summary.json" ]; then
          echo "{\"arm\": \"$TAG\", \"seed\": $s, \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$ck\", \"cfg_options\": \"${SELOPT[*]}\", \"out\": \"$out\"}" >> "$R/val_use.jsonl"
          run_gpu "0 1 2 3" "$out/eval_$(date +%m%d_%H%M).log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py "$TEST" "$ck" --eval bbox \
              --out "$out/results.pkl" --cfg-options evaluation.jsonfile_prefix="$out" "${SELOPT[@]}" cudnn_benchmark=False
          log "[$TAG] 시드 $s val 결정적 평가(1회) GPU[$GPU] → $out"
          watch "$BGPID" || die "val 평가 실패: $out"
          [ -f "$out/metrics_summary.json" ] || die "metrics_summary.json 없음: $out"
      fi
      if [ ! -f "$out/planning_nusc.json" ]; then
          CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" \
              > "$out/planning_eval.log" 2>&1 || die "계획 평가 실패: $out"
      fi
      log "[$TAG] 시드 $s 최종 평가 완료: $out" ) 7>&-
}

arm_run() {   # 하위 셸: 한 갈래 전체
    arm_setup "$1"
    ( ACTIVE=(); LOG=$R/arm_$TAG.log
      local SM=$R/smoke_$TAG; mkdir -p "$SM"
      if [ "$ARM" = T ] && [ ! -f "$R/GPU_TEST_OK" ]; then
          run_gpu "0 1 2 3" "$R/gpu_test_dn_mapdiff.log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/verify_mapdiff/test_dn_mapdiff_gpu.py "$FIN1_LD"
          log "[$TAG] GPU 시험(DN + 정제기 대 DN, 실제 시작 가중치) GPU[$GPU]"
          watch "$BGPID" || die "GPU 시험 실패($R/gpu_test_dn_mapdiff.log) — 학습하지 않음"
          grep -q "실패: 없음" "$R/gpu_test_dn_mapdiff.log" || die "GPU 시험 결과 확인 실패"
          touch "$R/GPU_TEST_OK"; log "[$TAG] GPU 시험 통과"
      fi
      [ -f "$S1/iter_$IT1.pth" ] || smoke_train "$C1" "$SM/s1" 4
      train "$C1" "$S1" "$IT1"
      ema_convert "$S1" "$IT1" "$C1"
      link_final "$FIN1" "$S1" "$IT1"
      [ -f "$S2/iter_$IT2.pth" ] || smoke_train "$C2" "$SM/s2" 6
      train "$C2" "$S2" "$IT2"
      ema_convert "$S2" "$IT2" "$C2"
      link_final "$FIN2" "$S2" "$IT2"
      local CK2=$S2/iter_${IT2}_ema.pth DUMP=${S2}_ema_plan_scorer/dump_train
      if [ ! -f "$TGT/targets_mcmc.npz" ]; then
          mkdir -p "$(dirname "$DUMP")" results/mcmc_sft
          run_gpu "0 1 3" "$(dirname "$DUMP")/dump_train.log" $PY tools/plan_scorer/dump_plan_feats.py "$TEST" "$CK2" --split train --out "$DUMP" --workers 8
          log "[$TAG] train 덤프(2단계 EMA, $TEST) GPU[$GPU]"
          watch "$BGPID" || die "train 덤프 실패($(dirname "$DUMP")/dump_train.log)"
          local INFO; INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
          CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
              --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
              --no_reverse_m 0.05 > results/mcmc_sft/gen_dnfinal_lang_${TAG}_v23.log 2>&1 || die "정답 생성 실패"
          [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
      fi
      log "[$TAG] MCMC 정답: $TGT/targets_mcmc.npz"
      smoke_train "$C3" "$SM/s3" 6 load_from="$FIN2"
      local pids=() s
      for s in $SEEDS; do seed_pipeline "$s" & pids+=($!); sleep 60; done
      local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
      [ $rc = 0 ] || die "갈래 $TAG 시드 하위 셸 실패($R/${TAG}_seed*.log)"
      touch "$R/ARM_DONE_$TAG"; log "=== 갈래 $TAG 완료 ===" ) 7>&-
}

# ---------------------------------------------------------------- 시작
log "=== 언어 + DN + 지도 확산 정제기 체인 시작 ARMS=[$ARMS] SEEDS=[$SEEDS] (DEVICE_LOST 기준 $DL0) ==="
CUDA_VISIBLE_DEVICES="" $PY tools/verify_mapdiff/check_dn_mapdiff_configs.py >> "$LOG" 2>&1 || die "config 대조 실패(tools/verify_mapdiff/check_dn_mapdiff_configs.py)"
for f in tools/train.py tools/test.py tools/ema_to_ckpt.py tools/plan_scorer/dump_plan_feats.py tools/mcmc_sft/gen_mcmc_targets.py \
         tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/det_dn_register.py tools/map_diffusion_dn_register.py \
         tools/verify_mapdiff/test_dn_mapdiff_gpu.py tools/nusc_map_diffusion/decide_dn_mapdiff.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
log "CPU 검사(config 대조·파일) 통과"
n=0
until [ -f "$FIN1_LD" ]; do
    guard || { kill_all_ours; exit 3; }
    [ $((n % 12)) = 0 ] && log "언어 + DN 1단계 최종 EMA($FIN1_LD) 대기"
    n=$((n + 1)); sleep 300
done
log "시작 가중치 있음: $FIN1_LD → $(readlink -f "$FIN1_LD")"
if [ ! -f "$R/CPU_TEST_OK" ]; then
    CUDA_VISIBLE_DEVICES="" $PY tools/verify_mapdiff/test_dn_mapdiff_cpu.py "$FIN1_LD" > "$R/cpu_test_dn_mapdiff.log" 2>&1 \
        && grep -q "실패: 없음" "$R/cpu_test_dn_mapdiff.log" || die "CPU 적재 시험 실패($R/cpu_test_dn_mapdiff.log)"
    touch "$R/CPU_TEST_OK"; log "CPU 적재 시험(최종 시작 가중치) 통과"
fi
APIDS=()
for a in $ARMS; do
    [ -f "$R/ARM_DONE_$( [ "$a" = T ] && echo mapdiff || echo ftctl )" ] && continue
    arm_run "$a" & APIDS+=($!); log "갈래 $a 하위 셸 $!"; sleep 120
done
rc=0; for p in "${APIDS[@]:-}"; do [ -n "$p" ] && { wait "$p" || rc=1; }; done
[ $rc = 0 ] || die "갈래 실패(기록 $R/arm_*.log)"
# 판정: 언어 + DN 3 시드 결과(언어 체인)가 있어야 한다
n=0
until ( for s in $SEEDS; do [ -f "results/eval_hipad_nusc_dnfinal_lang_stage3_sft_mcmc_s${s}_ema_det_sel/planning_nusc.json" ] || exit 1; done ); do
    guard || exit 3
    [ $((n % 12)) = 0 ] && log "언어 + DN 3 시드 val 결과 대기"; n=$((n + 1)); sleep 300
done
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_map_diffusion/decide_dn_mapdiff.py --out "$R/verdict.json" 2>&1 | tee -a "$LOG" || die "판정 실패"
log "=== 전체 완료 (판정 $R/verdict.json, val 사용 기록 $R/val_use.jsonl) ==="
