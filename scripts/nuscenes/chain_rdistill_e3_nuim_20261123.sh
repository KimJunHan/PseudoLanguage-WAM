#!/bin/bash
# 수정(2026-11-23): 사용자 지시 "nuScenes 인지 향상(카메라 + 언어 캐시 추론 유지)" — 새 체인 스크립트(기동은 독립 검토 2회 + 사용자 승인 뒤).
#   설계 docs/nusc_perception_boost_20261123.md. 레이더 토큰 1단계 EMA 교사 → 언어 학생 예측 증류를 2단계·MCMC SFT 에 건다.
#   절차는 LaQ-AD 최종 지정(results/nusc_final_designation_20261114.txt)·scripts/nuscenes/chain_token_sensor_e3_nuim_20261117.sh 와 같다:
#     1) 2단계 학습 configs/nuscenes/v2_teacher/stage2/radar_distill/train_e3_nuim_rdistill.py → results/$S2
#        (load_from = 언어 1단계 EMA results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth, 35,160 iter, EMA)
#     2) EMA 변환(tools/ema_to_ckpt.py --config = 평가 config; 증류 학습 config 와 state_dict 키가 같고 교사 적재가 없다)
#     3) 2단계 EMA 평가(결정적: HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False, rescore box = 기본) + 계획 평가 → evaluation/${S2}_ema_det
#        평가 config = 기존 configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py(일반 SparseDetector, 카메라 + 언어 캐시; 레이더 읽지 않음)
#     4) MCMC 정답용 train 덤프(EMA, LaQ-AD 와 같음) scripts/nuscenes/run_plan_scorer.sh STAGES=dump_train
#     5) 정답 생성 tools/mcmc_sft/gen_mcmc_targets.py(v2.3 인자 같음) → $TGT/targets_mcmc.npz
#     6) MCMC SFT 시드별(.../radar_distill/sft_mcmc_rdistill.py --seed s, 7,032 iter) → EMA 변환
#     7) train(scene_stride 4)에서 splat rescore 설정 선택 → val 결정적 평가 + 계획 평가 → results/eval_${S3}_s<seed>_ema_det_sel
#     8) 3 시드 평균·표준편차 요약 results/${S3}_3seed_det_sel_summary.txt (계획 L2·충돌 + 검출 mAP·NDS·TP 오차 + 지도 mAP + AMOTA·AMOTP)
#   병렬(선택): 2단계·정답이 끝난 뒤 다른 GPU 에서 시드 일부를 돌리려면
#     GPU=0 HIPAD_ALLOW_GPU0=1 SEEDS="2" WAIT_TARGETS=1 setsid nohup bash <이 스크립트 사본> > results/cloud_gpu0_rdistill_s2.log 2>&1 < /dev/null &
#     (WAIT_TARGETS=1 은 1)~5) 를 하지 않고 정답 파일이 생길 때까지 기다린다. 잠금은 GPU 마다 + 작업 폴더마다.)
#     이때 주 체인은 SEEDS="0 1" 로 띄울 것(시드 2 를 두 체인이 함께 맡지 않게).
#   사용(검토 2회 + 사용자 승인 뒤, 실행 중 편집 금지 → 실행마다 사본으로):
#     cp scripts/nuscenes/chain_rdistill_e3_nuim_20261123.sh results/chain_rdistill.run_$(date +%m%d_%H%M).sh
#     setsid nohup bash results/chain_rdistill.run_<시각>.sh > results/cloud_gpu1_rdistill_e3_nuim.log 2>&1 < /dev/null &
#   CHAIN_DRYRUN=1 이면 사전 검사만 하고 끝낸다. 끝난 단계는 건너뛰고(재개), 실패하면 멈춘다(건너뛰기·무시 없음).
G=${GPU:-1}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -e
set -o pipefail

D=configs/nuscenes/v2_teacher/stage2/radar_distill
S2TR=$D/train_e3_nuim_rdistill.py
S3TR=$D/sft_mcmc_rdistill.py
TE=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
S1CK=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
TCK=results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill
S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill
IT2=35160; IT3=7032
TGT=results/mcmc_sft/nuim_e3_rdistill_v23
SEEDS=${SEEDS:-"0 1 2"}
EVAL_EXTRA=(cudnn_benchmark=False)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"

exec 7>"results/.chain_rdistill_e3_nuim_gpu$G.lock"; flock -n 7 || die "이 GPU 의 증류 체인이 이미 실행 중"
# 수정(2026-11-23, 검토 B): 덤프·splat 선택 도구가 허용하는 GPU 만(GPU1, 또는 GPU0 + HIPAD_ALLOW_GPU0=1) — 12 h 뒤 멈추지 않게 미리 확인
case "$G" in 1) ;; 0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || die "GPU0 은 HIPAD_ALLOW_GPU0=1 필요" ;; *) die "GPU$G 는 지원 안 함(1 또는 0)" ;; esac
# 수정(2026-11-23, 검토 A·B): 작업 폴더별 잠금(같은 폴더에 두 학습이 동시에 들어가지 않게). fd 8 = 2단계, fd 9 = SFT 시드
lock_dir() { local fd=$1 name=$2; eval "exec $fd>\"results/.rdistill_wd_$name.lock\""; flock -n $fd || die "작업 폴더 $name 를 다른 체인이 쓰는 중"; }
log "=== 레이더 교사 예측 증류 체인 시작: GPU$G, 시드 [$SEEDS], WAIT_TARGETS=${WAIT_TARGETS:-0} ==="
check_gpu 0

# ---- 사전 검사 ----
for f in $S2TR $S3TR $TE $S1CK $TCK configs/nuscenes/token_radar/e3_nuim/stage1/train.py \
         models/distill/perception_distill.py tools/perception_distill_register.py \
         data/infos/nuscenes_fusion_infos_train.pkl data/infos/nuscenes_infos_val.pkl \
         tools/mcmc_sft/gen_mcmc_targets.py tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/ema_to_ckpt.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
$PY - "$S2TR" "$S3TR" "$TE" "$S1CK" "$TCK" "$S2" "$IT2" "$TGT" <<'PYEOF' || die "config 연결 검사 실패"
import sys
from mmcv import Config
f2, f3, fte, S1CK, TCK, S2, IT2, TGT = sys.argv[1:]
s2, s3, te = Config.fromfile(f2), Config.fromfile(f3), Config.fromfile(fte)
for c in (s2, s3):
    assert c.model.type == "PerceptionDistillSparseDetector", c.model.type
    assert c.model.distill_teacher.checkpoint == TCK and c.model.distill_teacher.num_stream_groups == c.optimizer_config.cumulative_iters == 6
    assert c.data.train.type == "NuScenes3DFusionDataset" and c.data.train.ann_file.endswith("nuscenes_fusion_infos_train.pkl")
    assert any(p["type"] == "LoadRadarPointsMultiSweeps" for p in c.data.train.pipeline)
    assert c.model.head.onedecoder_head.task_specific_ffn_norm is True
    # BBoxRotation 은 data_aug_conf.rot3d_range 로 GT·투영만 돌리고 레이더 점은 돌리지 않으므로 항등이어야 함(rand_flip 은 영상·투영만 바꿔 무관)
    assert list(c.data.train.data_aug_conf["rot3d_range"]) == [0, 0], c.data.train.data_aug_conf
assert s2.load_from.lstrip("./") == S1CK.lstrip("./"), s2.load_from
assert s2.runner.max_iters == int(IT2)
assert s3.load_from == f"./results/{S2}/iter_{IT2}_ema.pth", s3.load_from
assert s3.data.train.plan_sft_target_file == f"{TGT}/targets_mcmc.npz"
assert s3.runner.max_iters == 7032 and s3.optimizer.lr == 2e-6
# 추론 = 카메라 + 언어 캐시(레이더·LiDAR 점을 읽지 않음), 일반 SparseDetector
assert te.model.type == "SparseDetector"
assert not any("Points" in p["type"] or "Radar" in p["type"] for p in te.data.test.pipeline), te.data.test.pipeline
print("[OK] config 연결")
PYEOF
[ "${CHAIN_DRYRUN:-0}" = 1 ] && { log "CHAIN_DRYRUN=1 — 사전 검사 통과, 종료"; exit 0; }

wait_gpu_free() {
    local n
    while : ; do
        n=$(nvidia-smi -i "$G" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU$G 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}
det_eval() {  # det_eval <test cfg> <ckpt> <out> [cfg-options...] — 평가 프로세스에만 HIPAD_DAF_DETERMINISTIC=1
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
ema_convert() {  # ema_convert <wd> <iter>
    [ -f "$1/iter_$2_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$1" "$2" --config "$TE" || die "EMA 변환 실패: $1 $2"
}

wd=results/$S2
if [ "${WAIT_TARGETS:-0}" = 1 ]; then
    while [ ! -f "$TGT/targets_mcmc.npz" ]; do log "정답 파일($TGT/targets_mcmc.npz) 대기 → 10분 뒤 다시 확인"; sleep 600; done
else
    # ---- 1)~3) 2단계 ----
    if [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ]; then log "2단계 학습 이미 완료 — 건너뜀"; else
        wait_gpu_free
        lock_dir 8 "$S2"
        run_train $S2TR "$wd" || die "2단계 학습 실패"
        [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ] || die "iter_$IT2.pth / ema_iter_$IT2.pth 없음"
    fi
    ema_convert "$wd" $IT2
    out=evaluation/${S2}_ema_det
    if [ ! -f "$out/planning_nusc.json" ]; then
        wait_gpu_free
        det_eval $TE "$wd/iter_${IT2}_ema.pth" "$out" || die "2단계 평가 실패: $out"
        $PY tools/eval_nusc_planning.py $TE "$out/results.pkl" --out "$out/planning_nusc.json" || die "2단계 계획 평가 실패: $out"
    fi
    log "2단계 EMA 평가 완료: $out"
    # ---- 4)~5) MCMC 정답 ----
    DUMP=results/${S2}_ema_plan_scorer/dump_train
    if [ ! -f "$TGT/targets_mcmc.npz" ]; then
        wait_gpu_free
        STAGES=dump_train CFG=$TE CKPT=$wd/iter_${IT2}_ema.pth RESULTS=$out/results.pkl \
            bash scripts/nuscenes/run_plan_scorer.sh "${S2}_ema" || die "train 덤프 실패"
        INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
        CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
            --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
            --no_reverse_m 0.05 2>&1 | tee "results/mcmc_sft/gen_nuim_e3_rdistill_v23.log" || die "정답 생성 실패"
        [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
    fi
fi

# ---- 6)~7) MCMC SFT 시드별 학습·최종 평가 ----
for s in $SEEDS; do
    wd=results/${S3}_s$s
    if [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ]; then log "SFT 시드 $s 학습 이미 완료 — 건너뜀"; else
        wait_gpu_free
        lock_dir 9 "${S3}_s$s"
        run_train $S3TR "$wd" --seed "$s" || die "SFT 시드 $s 학습 실패"
        [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ] || die "SFT 시드 $s 체크포인트 없음"
    fi
    ema_convert "$wd" $IT3
    ck=$wd/iter_${IT3}_ema.pth
    out=results/eval_${S3}_s${s}_ema_det_sel
    [ -f "$out/planning_nusc.json" ] && continue
    sel=$out/splat_rescore_trainsel
    mkdir -p "$out"
    if [ ! -f "$sel/cfg_options.txt" ]; then
        wait_gpu_free
        ( export HIPAD_DAF_DETERMINISTIC=1
          $PY tools/select_splat_rescore.py dump $TE "$ck" --out "$sel" --scene_stride 4 --cfg-options "$BOX" ) \
            2>&1 | tee -a "$out.splat_sel.log" || die "splat 선택 train 기록 실패: $sel"
        CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select $TE --out "$sel" --checkpoint "$ck" \
            2>&1 | tee -a "$out.splat_sel.log" || die "splat 선택 실패: $sel"
    fi
    read -r -a SELOPT < "$sel/cfg_options.txt"
    log "시드 $s rescore 설정: ${SELOPT[*]}"
    wait_gpu_free
    det_eval $TE "$ck" "$out" "${SELOPT[@]}" || die "최종 평가 실패: $out"
    $PY tools/eval_nusc_planning.py $TE "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
done

# ---- 8) 요약(모든 시드가 끝났을 때만) ----
ALL="0 1 2"
for s in $ALL; do [ -f "results/eval_${S3}_s${s}_ema_det_sel/planning_nusc.json" ] || { log "시드 $s 최종 평가가 아직 없다 — 요약은 다른 체인이 끝난 뒤"; exit 0; }; done
SUM=results/${S3}_3seed_det_sel_summary.txt
$PY - "$S3" "$ALL" > "$SUM" <<'PYEOF' || die "요약 실패"
import ast, glob, json, os, sys, numpy as np
S3, seeds = sys.argv[1], sys.argv[2].split()
def last_metrics(d):
    logs = sorted(glob.glob(f"{d}/eval_*.log"), key=os.path.getmtime)
    for line in reversed(open(logs[-1]).read().splitlines()):
        if line.startswith("{'mAP'"):
            return ast.literal_eval(line)
    raise RuntimeError(f"지표 줄 없음: {logs[-1]}")
dirs = [f"results/eval_{S3}_s{s}_ema_det_sel" for s in seeds]
P = [json.load(open(f"{d}/planning_nusc.json")) for d in dirs]
M = [last_metrics(d) for d in dirs]
print(f"{S3} 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore (LaQ-AD 최종 지정과 같은 절차)")
sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {sd(v):.4f} 시드별 {[round(float(x), 4) for x in v]}")
for k in ("mAP", "NDS", "mATE", "mASE", "mAOE", "mAVE", "mAAE", "mAP_normal", "ped_crossing", "divider", "boundary",
          "tracking/amota", "tracking/amotp", "tracking_raw/amota", "tracking_raw/amotp", "car_min_ade_err"):
    v = np.array([m[k] for m in M]); print(f"{k} 평균 {v.mean():.4f} 표준편차 {sd(v):.4f} 시드별 {[round(float(x), 4) for x in v]}")
print("비교(같은 절차 3 시드 평균): 현 LaQ-AD 최종 mAP .4248 NDS .5339 지도 .5548 AMOTA .4022 AMOTP 1.276 L2 .4911 / "
      "레이더 토큰 최종 .4290 / .5467 / .5729 / .4241 / 1.277 / HiP-AD 논문 .424 / .535 / .571 / .406")
PYEOF
cat "$SUM"
log "=== 완료 ==="
