#!/bin/bash
# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" + 사용자 결정(18:3x) — 가상 센서 체인, GPU3.
#   설계: docs/pseudo_sensor_from_language_20261117.md. LaQ-AD 최종 nuScenes 레시피 전체(1단계 → 2단계 → MCMC SFT 3 시드)를
#   scripts/nuscenes/chain_token_sensor_e3_nuim_20261117.sh 와 같은 절차·같은 평가로 돈다. 다른 점:
#     - 변형 인자 b(언어만 읽는 생성기, 주장) | c(언어 + 카메라, 상한 참고). config 접미사 "" / "_c".
#     - 0) 학습 정답(가상 센서 BEV) 미리 만들기 — CPU 전용(tools/pseudo_sensor/build_bev_targets.py, train 28,130 + val 6,019).
#     - GPU3 에 다른 compute 프로세스가 하나도 없을 때까지 기다렸다가 각 GPU 단계를 시작한다(사용자 결정: GPU3 진단 작업 먼저).
#     - 최종 단계(SFT 시드별 EMA)에서 절제 평가를 더한다(같은 train 선택 rescore 설정, 결정적 커널):
#         gate0  : qwen_token_attn.eval_gate_scale=0.0   (언어·가상 센서 경로 전체를 끔)
#         droppseudo : pseudo_sensor.eval_kv_drop=pseudo  (디코더 K/V 에서 가상 센서 토큰만 뺌)
#         droplang   : pseudo_sensor.eval_kv_drop=language(디코더 K/V 에서 언어 토큰만 뺌 — 언어→가상 센서→주행 경로만 남김)
#       절제는 ABL_SEEDS(기본 "0") 시드만. 그리고 가상 센서 지표(실제 센서 대비, eval_pseudo_sensor.py)를 모든 시드에 대해
#       정상·언어 섞기(--shuffle-language) 두 번 + train 사전 분포 기준선.
#   단계는 끝난 것을 건너뛰고(재개), 실패하면 멈춘다(건너뛰기·무시 없음).
#   사용(정답 → (a) 교사 토큰 3D 탐침 결과, (b) 독립 검토 2회, (c) 사용자 승인 뒤에만):
#     setsid nohup bash scripts/nuscenes/chain_pseudo_sensor_e3_nuim_20261117.sh b > results/cloud_gpu3_pseudo_sensor_b_e3_nuim.log 2>&1 < /dev/null &
#   CHAIN_DRYRUN=1 이면 사전 검사만. SEEDS(기본 "0 1 2"), ABL_SEEDS(기본 "0"), TARGET_WORKERS(기본 16).
V=${1:-}
case "$V" in
    b) X="" ;;
    c) X="_c" ;;
    *) echo "사용: $0 <b|c>"; exit 1 ;;
esac
G=3
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail

C=configs/nuscenes/pseudo_sensor/e3_nuim
S1=hipad_nusc_pseudo_sensor_${V}_e3_nuim_stage1
S2=hipad_nusc_pseudo_sensor_${V}_e3_nuim_stage2
S3=hipad_nusc_pseudo_sensor_${V}_e3_nuim_stage3_sft_mcmc
IT1=175600; IT2=35160; IT3=7032
TGT=results/mcmc_sft/pseudo_sensor_${V}_e3_nuim_v23
PST=data/nuscenes/pseudo_sensor_bev48
SEEDS=${SEEDS:-"0 1 2"}
ABL_SEEDS=${ABL_SEEDS:-"0"}
EVAL_EXTRA=(cudnn_benchmark=False)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
S1TR=$C/stage1/train$X.py; S1TE=$C/stage1/test$X.py
S2TR=$C/stage2/train$X.py; S2TE=$C/stage2/test$X.py
S3TR=$C/mcmc_sft/sft_mcmc$X.py
[ "$V" = c ] && S3TR=$C/mcmc_sft/sft_mcmc_c.py

exec 7>"results/.chain_pseudo_sensor_${V}_e3_nuim.lock"; flock -n 7 || die "이 변형 체인이 이미 실행 중"
log "=== 가상 센서 체인 시작: 변형 $V, GPU$G ==="
check_gpu 0

# ---- 사전 검사 ----
for f in $S1TR $S1TE $S2TR $S2TE $S3TR \
         ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
         data/infos/nuscenes_fusion_infos_train.pkl data/infos/nuscenes_fusion_infos_val.pkl \
         tools/pseudo_sensor/build_bev_targets.py tools/pseudo_sensor/eval_pseudo_sensor.py \
         tools/mcmc_sft/gen_mcmc_targets.py tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/ema_to_ckpt.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
$PY - "$S1TR" "$S2TR" "$S3TR" "$S1" "$S2" "$IT1" "$IT2" "$TGT" "$PST" "$V" <<'PYEOF' || die "config 연결 검사 실패"
import sys
from mmcv import Config
f1, f2, f3, S1, S2, IT1, IT2, TGT, PST, V = sys.argv[1:]
s1, s2, s3 = Config.fromfile(f1), Config.fromfile(f2), Config.fromfile(f3)
assert s1.runner.max_iters == int(IT1) and s1.optimizer_config.cumulative_iters == 4, s1.runner.max_iters
assert s1.custom_hooks[0].update_every == 4 and s1.model.head.onedecoder_head.task_specific_ffn_norm is True
assert s2.runner.max_iters == int(IT2) and s2.model.head.onedecoder_head.task_specific_ffn_norm is True
assert s2.load_from == f"./results/{S1}/iter_{IT1}_ema.pth", s2.load_from
assert s3.load_from == f"./results/{S2}/iter_{IT2}_ema.pth", s3.load_from
assert s3.data.train.plan_sft_target_file == f"{TGT}/targets_mcmc.npz", s3.data.train.plan_sft_target_file
assert s3.runner.max_iters == 7032
for c in (s1, s2, s3):
    assert c.model.type == "PseudoSensorSparseDetector" and c.model.pseudo_sensor.use_camera == (V == "c")
    assert c.run_name.startswith(f"hipad_nusc_pseudo_sensor_{V}_e3_nuim")
    ld = [p for p in c.data.train.pipeline if p["type"] == "LoadPseudoSensorBEVTargets"]
    assert len(ld) == 1 and ld[0]["root"] == PST, ld
    assert not any(p["type"] == "LoadPseudoSensorBEVTargets" for p in c.data.test.pipeline)   # 추론 = 카메라 + 언어
print("[OK] config 연결")
PYEOF
[ "${CHAIN_DRYRUN:-0}" = 1 ] && { log "CHAIN_DRYRUN=1 — 사전 검사 통과, 종료"; exit 0; }

# ---- GPU 대기: GPU3 에 compute 프로세스가 하나도 없을 때 ----
wait_gpu_free() {
    local n
    while : ; do
        n=$(nvidia-smi -i "$G" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패"
        [ -z "$n" ] && return 0
        log "GPU$G 사용 중(PID $(echo $n | tr '\n' ' ')) → 10분 뒤 다시 확인"; sleep 600
    done
}
det_eval() {  # det_eval <test cfg> <ckpt> <out> [cfg-options...] — 결정적 평가(평가 프로세스에만 HIPAD_DAF_DETERMINISTIC=1)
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

# ---- 0) 학습 정답(CPU) ----
NT=$(ls "$PST" 2>/dev/null | grep -c '\.npy$' || true)
if [ "$NT" -lt 34149 ] || [ ! -f "$PST/prior_train.npz" ]; then
    log "가상 센서 정답 만들기($PST, 현재 $NT / 34,149) — CPU"
    CUDA_VISIBLE_DEVICES="" $PY tools/pseudo_sensor/build_bev_targets.py --split train val --out "$PST" \
        --workers "${TARGET_WORKERS:-16}" 2>&1 | tee -a "results/pseudo_sensor_bev48_build.log" || die "정답 만들기 실패"
    NT=$(ls "$PST" | grep -c '\.npy$')
    [ "$NT" -ge 34149 ] && [ -f "$PST/prior_train.npz" ] || die "정답 수 $NT < 34,149 또는 prior_train.npz 없음"
fi
log "가상 센서 정답 $NT 개 확인"

# ---- 1단계 ----
wd=results/$S1
if [ -f "$wd/iter_$IT1.pth" ] && [ -f "$wd/ema_iter_$IT1.pth" ]; then log "1단계 학습 이미 완료 — 건너뜀"; else
    wait_gpu_free
    run_train $S1TR "$wd" || die "1단계 학습 실패"
    [ -f "$wd/iter_$IT1.pth" ] && [ -f "$wd/ema_iter_$IT1.pth" ] || die "iter_$IT1.pth / ema_iter_$IT1.pth 없음"
fi
ema_convert "$wd" $IT1 $S1TR
for v in "" _ema; do
    out=evaluation/${S1}${v}_det
    [ -f "$out/metrics_summary.json" ] && continue
    ck=$wd/iter_$IT1.pth; [ "$v" = _ema ] && ck=$wd/iter_${IT1}_ema.pth
    wait_gpu_free
    det_eval $S1TE "$ck" "$out" || die "1단계 평가 실패: $out"
done
log "1단계 평가 완료: evaluation/${S1}_det, evaluation/${S1}_ema_det"

# ---- 2단계 ----
wd=results/$S2
if [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ]; then log "2단계 학습 이미 완료 — 건너뜀"; else
    wait_gpu_free
    run_train $S2TR "$wd" || die "2단계 학습 실패"
    [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ] || die "iter_$IT2.pth / ema_iter_$IT2.pth 없음"
fi
ema_convert "$wd" $IT2 $S2TR
for v in "" _ema; do
    out=evaluation/${S2}${v}_det
    [ -f "$out/planning_nusc.json" ] && continue
    ck=$wd/iter_$IT2.pth; [ "$v" = _ema ] && ck=$wd/iter_${IT2}_ema.pth
    wait_gpu_free
    det_eval $S2TE "$ck" "$out" || die "2단계 평가 실패: $out"
    $PY tools/eval_nusc_planning.py $S2TE "$out/results.pkl" --out "$out/planning_nusc.json" || die "2단계 계획 평가 실패: $out"
done
log "2단계 평가 완료: evaluation/${S2}_det, evaluation/${S2}_ema_det"

# ---- MCMC SFT 정답 ----
DUMP=results/${S2}_ema_plan_scorer/dump_train
if [ ! -f "$TGT/targets_mcmc.npz" ]; then
    wait_gpu_free
    STAGES=dump_train CFG=$S2TE CKPT=$wd/iter_${IT2}_ema.pth RESULTS=evaluation/${S2}_ema_det/results.pkl \
        bash scripts/nuscenes/run_plan_scorer.sh "${S2}_ema" || die "train 덤프 실패"
    INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
        --no_reverse_m 0.05 2>&1 | tee "results/mcmc_sft/gen_pseudo_sensor_${V}_e3_nuim_v23.log" || die "정답 생성 실패"
    [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
fi

# ---- MCMC SFT 시드별 학습·최종 평가(+ 절제·가상 센서 지표) ----
for s in $SEEDS; do
    wd=results/${S3}_s$s
    if [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ]; then log "SFT 시드 $s 학습 이미 완료 — 건너뜀"; else
        wait_gpu_free
        run_train $S3TR "$wd" --seed "$s" || die "SFT 시드 $s 학습 실패"
        [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ] || die "SFT 시드 $s 체크포인트 없음"
    fi
    ema_convert "$wd" $IT3 $S3TR
    ck=$wd/iter_${IT3}_ema.pth
    out=results/eval_${S3}_s${s}_ema_det_sel
    sel=$out/splat_rescore_trainsel
    mkdir -p "$out"
    if [ ! -f "$sel/cfg_options.txt" ]; then
        wait_gpu_free
        ( export HIPAD_DAF_DETERMINISTIC=1
          $PY tools/select_splat_rescore.py dump $S2TE "$ck" --out "$sel" --scene_stride 4 --cfg-options "$BOX" ) \
            2>&1 | tee -a "$out.splat_sel.log" || die "splat 선택 train 기록 실패: $sel"
        CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select $S2TE --out "$sel" --checkpoint "$ck" \
            2>&1 | tee -a "$out.splat_sel.log" || die "splat 선택 실패: $sel"
    fi
    read -r -a SELOPT < "$sel/cfg_options.txt"
    log "시드 $s rescore 설정: ${SELOPT[*]}"
    if [ ! -f "$out/planning_nusc.json" ]; then
        wait_gpu_free
        det_eval $S2TE "$ck" "$out" "${SELOPT[@]}" || die "최종 평가 실패: $out"
        $PY tools/eval_nusc_planning.py $S2TE "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
    fi
    # 가상 센서 지표(실제 센서 대비) — 정상 / 언어 섞기 + 사전 분포 기준선
    for sh in "" shuffle; do
        pj=results/eval_${S3}_s${s}_ema_pseudo_sensor${sh:+_$sh}.json
        [ -f "$pj" ] && continue
        wait_gpu_free
        $PY tools/pseudo_sensor/eval_pseudo_sensor.py $S2TE "$ck" --out "$pj" --prior "$PST/prior_train.npz" \
            ${sh:+--shuffle-language} 2>&1 | tail -40 || die "가상 센서 지표 실패: $pj"
    done
    # 절제(ABL_SEEDS 만)
    case " $ABL_SEEDS " in *" $s "*)
        for ab in gate0 droppseudo droplang; do
            case $ab in
                gate0) ABOPT="model.head.onedecoder_head.qwen_token_attn.eval_gate_scale=0.0" ;;
                droppseudo) ABOPT="model.pseudo_sensor.eval_kv_drop=pseudo" ;;
                droplang) ABOPT="model.pseudo_sensor.eval_kv_drop=language" ;;
            esac
            ao=${out}_$ab
            [ -f "$ao/planning_nusc.json" ] && continue
            wait_gpu_free
            det_eval $S2TE "$ck" "$ao" "${SELOPT[@]}" "$ABOPT" || die "절제 평가 실패: $ao"
            $PY tools/eval_nusc_planning.py $S2TE "$ao/results.pkl" --out "$ao/planning_nusc.json" || die "절제 계획 평가 실패: $ao"
        done ;;
    esac
done

# ---- 요약 ----
SUM=results/${S3}_3seed_det_sel_summary.txt
$PY - "$S3" "$SEEDS" "$ABL_SEEDS" > "$SUM" <<'PYEOF' || die "요약 실패"
import json, os, sys, numpy as np
S3, seeds, abl = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
P = [json.load(open(f"results/eval_{S3}_s{s}_ema_det_sel/planning_nusc.json")) for s in seeds]
D = [json.load(open(f"results/eval_{S3}_s{s}_ema_det_sel/metrics_summary.json")) for s in seeds]
print(f"{S3} 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore (LaQ-AD 최종 지정과 같은 절차)")
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}")
for k, key in (("mAP", "mean_ap"), ("NDS", "nd_score")):
    v = np.array([d[key] for d in D]); print(f"검출 {k} 평균 {v.mean():.4f} 시드별 {[round(float(x), 4) for x in v]}")
for s in abl:
    for ab in ("gate0", "droppseudo", "droplang"):
        o = f"results/eval_{S3}_s{s}_ema_det_sel_{ab}"
        if os.path.exists(f"{o}/planning_nusc.json"):
            p, d = json.load(open(f"{o}/planning_nusc.json")), json.load(open(f"{o}/metrics_summary.json"))
            print(f"절제 시드 {s} {ab}: mAP {d['mean_ap']:.4f} NDS {d['nd_score']:.4f} L2 avg {p['L2']['avg']:.4f} col avg {p['obj_box_col']['avg']:.4f}")
for s in seeds:
    for sh in ("", "_shuffle"):
        f = f"results/eval_{S3}_s{s}_ema_pseudo_sensor{sh}.json"
        if os.path.exists(f):
            r = json.load(open(f))
            for who in ("model", "prior"):
                if who in r:
                    print(f"가상 센서 시드 {s}{sh} {who}: " + ", ".join(f"{k} {v:.4f}" for k, v in r[who].items() if k != "num_samples"))
PYEOF
cat "$SUM"
log "=== 완료: 변형 $V ==="
