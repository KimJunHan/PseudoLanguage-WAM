#!/bin/bash
# 수정(2026-11-17): 사용자 결정 "option B" — LiDAR·레이더 토큰 비교를 LaQ-AD 최종 nuScenes 레시피 전체(1단계 → 2단계 → MCMC SFT 3 시드)로.
#   센서 하나당 GPU 1장: lidar = GPU1, radar = GPU0(HIPAD_ALLOW_GPU0=1, 시작 전 GPU0 측정 끝 표식 대기).
#   단계(끝난 단계는 재실행 때 건너뛴다; 실패하면 멈춘다 — 건너뛰기·무시 없음):
#     1) 1단계 학습  configs/nuscenes/token_<M>/e3_nuim/stage1/train.py → results/$S1 (1 GPU × 누적 4, 175,600 iter, EMA)
#     2) 1단계 EMA 변환(tools/ema_to_ckpt.py --config) → iter_175600_ema.pth
#     3) 1단계 평가(결정적: HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False) 원·EMA → evaluation/${S1}_det, ${S1}_ema_det
#     4) 2단계 학습  .../stage2/train.py(load_from = 1단계 EMA) → results/$S2 (35,160 iter, EMA)
#     5) 2단계 EMA 변환 → 6) 2단계 평가(결정적, rescore box = 기본) 원·EMA + 계획 평가 → evaluation/${S2}_det, ${S2}_ema_det
#     7) MCMC SFT 정답용 train 덤프(EMA, 결정적 커널 아님 — LaQ-AD 와 같음) scripts/nuscenes/run_plan_scorer.sh STAGES=dump_train
#     8) 정답 생성 tools/mcmc_sft/gen_mcmc_targets.py(LaQ-AD v2.3 과 같은 인자: eps 0.5, 10 단계, seed 20261105, smooth ℓ 1 s,
#        속도 구간 0.5/3/6/9, 후진 금지 0.05 m) → results/mcmc_sft/token_<M>_e3_nuim_v23/targets_mcmc.npz
#     9) MCMC SFT 시드 0·1·2(.../mcmc_sft/sft_mcmc.py --seed s, 7,032 iter) → EMA 변환
#     10) 최종 평가(LaQ-AD 최종 지정과 같은 절차, scripts/nuscenes/reeval_det_prevfinal_20261112.sh 의 sel 방식):
#         train(scene_stride 4)에서 splat rescore 설정 선택 → 그 설정으로 val 결정적 평가 + 계획 평가 → results/eval_${S3}_s<seed>_ema_det_sel
#     11) 3 시드 평균·표준편차 요약 results/${S3}_3seed_det_sel_summary.txt
#   사용(검토 2회 + 사용자 승인 뒤):
#     setsid nohup bash scripts/nuscenes/chain_token_sensor_e3_nuim_20261117.sh lidar > results/cloud_gpu1_token_lidar_e3_nuim.log 2>&1 < /dev/null &
#     setsid nohup bash scripts/nuscenes/chain_token_sensor_e3_nuim_20261117.sh radar > results/cloud_gpu0_token_radar_e3_nuim.log 2>&1 < /dev/null &
#   CHAIN_DRYRUN=1 이면 사전 검사만 하고 끝낸다. SEEDS 로 시드 목록을 바꿀 수 있다(기본 "0 1 2").
M=${1:-}
case "$M" in
    lidar) G=1 ;;
    radar) G=0 ;;
    *) echo "사용: $0 <lidar|radar>"; exit 1 ;;
esac
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail

C=configs/nuscenes/token_$M/e3_nuim
S1=hipad_nusc_token_${M}_e3_nuim_stage1
S2=hipad_nusc_token_${M}_e3_nuim_stage2
S3=hipad_nusc_token_${M}_e3_nuim_stage3_sft_mcmc
IT1=175600; IT2=35160; IT3=7032
TGT=results/mcmc_sft/token_${M}_e3_nuim_v23
SEEDS=${SEEDS:-"0 1 2"}
GPU0_MARK=results/navsim_ptq_latency_20261109/latency/.safetyfilter_latency_done
EVAL_EXTRA=(cudnn_benchmark=False)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"

exec 7>"results/.chain_token_${M}_e3_nuim.lock"; flock -n 7 || die "이 센서 체인이 이미 실행 중"
log "=== 토큰 비교 체인 시작: 센서 $M, GPU$G ==="
check_gpu 0

# ---- 사전 검사 ----
for f in $C/stage1/train.py $C/stage1/test.py $C/stage2/train.py $C/stage2/test.py $C/mcmc_sft/sft_mcmc.py \
         ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
         data/infos/nuscenes_fusion_infos_train.pkl data/infos/nuscenes_fusion_infos_val.pkl \
         tools/mcmc_sft/gen_mcmc_targets.py tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/ema_to_ckpt.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
# config 사이 연결(load_from·정답 경로·run_name)이 이 스크립트의 경로와 같은지
$PY - "$C" "$S1" "$S2" "$IT1" "$IT2" "$TGT" <<'PYEOF' || die "config 연결 검사 실패"
import sys
from mmcv import Config
C, S1, S2, IT1, IT2, TGT = sys.argv[1:]
s1 = Config.fromfile(f"{C}/stage1/train.py"); s2 = Config.fromfile(f"{C}/stage2/train.py"); s3 = Config.fromfile(f"{C}/mcmc_sft/sft_mcmc.py")
assert s1.runner.max_iters == int(IT1) and s1.optimizer_config.cumulative_iters == 4, (s1.runner.max_iters,)
assert s1.custom_hooks[0].update_every == 4 and s1.model.head.onedecoder_head.task_specific_ffn_norm is True
assert s2.runner.max_iters == int(IT2) and s2.model.head.onedecoder_head.task_specific_ffn_norm is True
assert s2.load_from == f"./results/{S1}/iter_{IT1}_ema.pth", s2.load_from
assert s3.load_from == f"./results/{S2}/iter_{IT2}_ema.pth", s3.load_from
assert s3.data.train.plan_sft_target_file == f"{TGT}/targets_mcmc.npz", s3.data.train.plan_sft_target_file
assert s3.runner.max_iters == 7032
for c in (s1, s2, s3):
    assert c.model.type == "SensorTokenSparseDetector" and c.data.train.type == "NuScenes3DFusionDataset"
print("[OK] config 연결")
PYEOF
[ "${CHAIN_DRYRUN:-0}" = 1 ] && { log "CHAIN_DRYRUN=1 — 사전 검사 통과, 종료"; exit 0; }

# ---- GPU 대기 ----
wait_gpu_free() {
    local n
    if [ "$G" = 0 ]; then
        while [ ! -f "$GPU0_MARK" ]; do log "GPU0 측정 끝 표식($GPU0_MARK) 대기 → 10분 뒤 다시 확인"; sleep 600; done
    fi
    while : ; do
        n=$(nvidia-smi -i "$G" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU$G 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}
# 결정적 평가(평가 프로세스에만 HIPAD_DAF_DETERMINISTIC=1)
det_eval() {  # det_eval <test cfg> <ckpt> <out> [cfg-options...]
    local cfg=$1 ck=$2 out=$3; shift 3
    ( export HIPAD_DAF_DETERMINISTIC=1
      $PY - <<'PYEOF' || exit 1
import os, sys
sys.path.insert(0, ".")
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1")
PYEOF
      run_eval "$cfg" "$ck" "$out" "$@" "${EVAL_EXTRA[@]}" ) || return 1
}
ema_convert() {  # ema_convert <wd> <iter> <train cfg>
    [ -f "$1/iter_$2_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$1" "$2" --config "$3" || die "EMA 변환 실패: $1 $2"
}

# ---- 1단계 ----
wd=results/$S1
if [ -f "$wd/iter_$IT1.pth" ] && [ -f "$wd/ema_iter_$IT1.pth" ]; then log "1단계 학습 이미 완료 — 건너뜀"; else
    wait_gpu_free
    run_train $C/stage1/train.py "$wd" || die "1단계 학습 실패"
    [ -f "$wd/iter_$IT1.pth" ] && [ -f "$wd/ema_iter_$IT1.pth" ] || die "iter_$IT1.pth / ema_iter_$IT1.pth 없음"
fi
ema_convert "$wd" $IT1 $C/stage1/train.py
for v in "" _ema; do
    out=evaluation/${S1}${v}_det
    [ -f "$out/metrics_summary.json" ] && continue
    ck=$wd/iter_$IT1.pth; [ "$v" = _ema ] && ck=$wd/iter_${IT1}_ema.pth
    wait_gpu_free
    det_eval $C/stage1/test.py "$ck" "$out" || die "1단계 평가 실패: $out"
done
log "1단계 평가 완료: evaluation/${S1}_det, evaluation/${S1}_ema_det"

# ---- 2단계 ----
wd=results/$S2
if [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ]; then log "2단계 학습 이미 완료 — 건너뜀"; else
    wait_gpu_free
    run_train $C/stage2/train.py "$wd" || die "2단계 학습 실패"
    [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ] || die "iter_$IT2.pth / ema_iter_$IT2.pth 없음"
fi
ema_convert "$wd" $IT2 $C/stage2/train.py
for v in "" _ema; do
    out=evaluation/${S2}${v}_det
    [ -f "$out/planning_nusc.json" ] && continue
    ck=$wd/iter_$IT2.pth; [ "$v" = _ema ] && ck=$wd/iter_${IT2}_ema.pth
    wait_gpu_free
    det_eval $C/stage2/test.py "$ck" "$out" || die "2단계 평가 실패: $out"
    $PY tools/eval_nusc_planning.py $C/stage2/test.py "$out/results.pkl" --out "$out/planning_nusc.json" || die "2단계 계획 평가 실패: $out"
done
log "2단계 평가 완료: evaluation/${S2}_det, evaluation/${S2}_ema_det"

# ---- MCMC SFT 정답 ----
DUMP=results/${S2}_ema_plan_scorer/dump_train
if [ ! -f "$TGT/targets_mcmc.npz" ]; then
    # 덤프는 샤드 단위 재개·완료 시 즉시 종료("[완료] 샤드 모두 있다")라 매번 불러도 된다(tools/plan_scorer/dump_plan_feats.py:151-155)
    wait_gpu_free
    STAGES=dump_train CFG=$C/stage2/test.py CKPT=$wd/iter_${IT2}_ema.pth RESULTS=evaluation/${S2}_ema_det/results.pkl \
        bash scripts/nuscenes/run_plan_scorer.sh "${S2}_ema" || die "train 덤프 실패"
    INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
        --no_reverse_m 0.05 2>&1 | tee "results/mcmc_sft/gen_token_${M}_e3_nuim_v23.log" || die "정답 생성 실패"
    [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
fi

# ---- MCMC SFT 시드별 학습·최종 평가 ----
for s in $SEEDS; do
    wd=results/${S3}_s$s
    if [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ]; then log "SFT 시드 $s 학습 이미 완료 — 건너뜀"; else
        wait_gpu_free
        run_train $C/mcmc_sft/sft_mcmc.py "$wd" --seed "$s" || die "SFT 시드 $s 학습 실패"
        [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ] || die "SFT 시드 $s 체크포인트 없음"
    fi
    ema_convert "$wd" $IT3 $C/mcmc_sft/sft_mcmc.py
    ck=$wd/iter_${IT3}_ema.pth
    out=results/eval_${S3}_s${s}_ema_det_sel
    [ -f "$out/planning_nusc.json" ] && continue
    sel=$out/splat_rescore_trainsel
    mkdir -p "$out"
    if [ ! -f "$sel/cfg_options.txt" ]; then
        wait_gpu_free
        ( export HIPAD_DAF_DETERMINISTIC=1
          $PY tools/select_splat_rescore.py dump $C/stage2/test.py "$ck" --out "$sel" --scene_stride 4 --cfg-options "$BOX" ) \
            2>&1 | tee -a "$out.splat_sel.log" || die "splat 선택 train 기록 실패: $sel"
        CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select $C/stage2/test.py --out "$sel" --checkpoint "$ck" \
            2>&1 | tee -a "$out.splat_sel.log" || die "splat 선택 실패: $sel"
    fi
    read -r -a SELOPT < "$sel/cfg_options.txt"
    log "시드 $s rescore 설정: ${SELOPT[*]}"
    wait_gpu_free
    det_eval $C/stage2/test.py "$ck" "$out" "${SELOPT[@]}" || die "최종 평가 실패: $out"
    $PY tools/eval_nusc_planning.py $C/stage2/test.py "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
done

# ---- 요약 ----
SUM=results/${S3}_3seed_det_sel_summary.txt
$PY - "$S3" "$SEEDS" > "$SUM" <<'PYEOF' || die "요약 실패"
import json, sys, numpy as np
S3, seeds = sys.argv[1], sys.argv[2].split()
P = [json.load(open(f"results/eval_{S3}_s{s}_ema_det_sel/planning_nusc.json")) for s in seeds]
D = [json.load(open(f"results/eval_{S3}_s{s}_ema_det_sel/metrics_summary.json")) for s in seeds]
print(f"{S3} 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore (LaQ-AD 최종 지정과 같은 절차)")
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}")
for k, key in (("mAP", "mean_ap"), ("NDS", "nd_score")):
    v = np.array([d[key] for d in D]); print(f"검출 {k} 평균 {v.mean():.4f} 시드별 {[round(float(x), 4) for x in v]}")
PYEOF
cat "$SUM"
log "=== 완료: $M ==="
