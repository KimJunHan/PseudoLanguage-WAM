#!/bin/bash
# 수정(2026-11-24): 사용자 지시 "짧은 시험을 통과한 갈래의 본 체인(2단계 → MCMC SFT 3 시드 → 최종 평가), 최종 평가에 train 으로 고른 추적 설정 적용" — 새 스크립트.
#   기동은 독립 검토 2회 + 사용자 승인 뒤(이 스크립트는 판정 결과 results/pilot6k_nusc_s2_decision.json 의 통과 갈래만 받는다).
#   절차는 scripts/nuscenes/chain_rdistill_e3_nuim_20261123.sh(레이더 증류 체인)와 같고, 7b) 단계가 더해진다:
#     1) 2단계 학습(35,160 iter) → 2) EMA 변환 → 3) 2단계 EMA val 결정적 평가 + 계획 평가 → 4) MCMC 정답용 train 덤프 → 5) 정답 생성(v2.3 인자)
#     6) MCMC SFT 시드별(7,032 iter) → EMA → 7) train(scene_stride 4)에서 splat rescore 선택 → val 결정적 평가 + 계획 평가
#     7b) train 부분집합 추론(같은 EMA, 7) 의 rescore 설정) → 추적 후처리(점수 문턱 × 재연결·게이트 배율·max_age) train 선택
#         (tools/select_track_postproc.py select) → val 최종 results.pkl 에 그대로 적용(apply; 추론 재실행 없음 — 후처리라 결과 동일 정의)
#         → <최종 폴더>_trksel/tracking_trainsel.json. 기본 설정과 같으면 7) 평가 값과 같은지 재현 검사.
#     8) 3 시드 요약(7) 지표 + 7b) AMOTA·AMOTP·선택 설정) → results/<S3>_3seed_det_sel_trksel_summary.txt
#   갈래(ARM):
#     0 증류 없음(현 LaQ-AD 최종) — 학습·7) 결과가 이미 있다(results/eval_prevfinal_m<시드>_ema_det_sel). 7b)·8) 만 한다.
#     1 레이더 증류 그대로 — 학습·7) 은 chain_rdistill_e3_nuim_20261123.sh 가 만든다(없으면 기다림, 여기서 학습하지 않음). 7b)·8) 만.
#     2 레이더 증류 + w_map_cls 0.33 — 전체(radar_distill/{train_e3_nuim_rdistill_mapcls033,sft_mcmc_rdistill_mapcls033}.py)
#     3 언어 1단계 EMA 자기 증류   — 전체(self_distill/{train_e3_nuim_selfdistill,sft_mcmc_selfdistill}.py)
#   평가 config 는 모두 configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py(일반 SparseDetector, 카메라 + 언어 캐시).
#   사용(실행 중 편집 금지 → 실행마다 사본):
#     cp scripts/nuscenes/chain_percep_arm_20261124.sh results/chain_percep_arm.run_$(date +%m%d_%H%M).sh
#     ARM=3 setsid nohup bash results/chain_percep_arm.run_<시각>.sh >> results/cloud_gpu1_chain_percep_arm3.log 2>&1 < /dev/null &
#     병렬 시드(다른 GPU): GPU=0 HIPAD_ALLOW_GPU0=1 ARM=3 SEEDS="2" WAIT_TARGETS=1 ... (주 체인은 SEEDS="0 1")
#   CHAIN_DRYRUN=1 이면 사전 검사만. REQUIRE_PASS=0 이면 판정 파일 검사를 끈다(기본 1). 끝난 단계는 건너뛰고, 실패하면 멈춘다.
G=${GPU:-1}
ARM=${ARM:?ARM=<0|1|2|3> 필요}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -e
set -o pipefail

case "$G" in 1) ;; 0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || die "GPU0 은 HIPAD_ALLOW_GPU0=1 필요" ;; *) die "GPU$G 는 지원 안 함(1 또는 0)" ;; esac
check_gpu 0

D=configs/nuscenes/v2_teacher/stage2
TE=$D/test_e3_nuim.py
S1CK=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
TCK=results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth
IT2=35160; IT3=7032
TRAIN=1
case "$ARM" in
  0) S2TR=$D/train_e3_nuim.py; S3TR=$D/mcmc_sft/sft_mcmc.py
     S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim; S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc
     TGT=results/mcmc_sft/nuim_e3_ema_v23; TRAIN=0; FINAL_FMT="results/eval_prevfinal_m%s_ema_det_sel" ;;
  1) S2TR=$D/radar_distill/train_e3_nuim_rdistill.py; S3TR=$D/radar_distill/sft_mcmc_rdistill.py
     S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill; S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill
     TGT=results/mcmc_sft/nuim_e3_rdistill_v23; TRAIN=0; FINAL_FMT="results/eval_${S3}_s%s_ema_det_sel" ;;
  2) S2TR=$D/radar_distill/train_e3_nuim_rdistill_mapcls033.py; S3TR=$D/radar_distill/sft_mcmc_rdistill_mapcls033.py
     S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill_mapcls033; S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill_mapcls033
     TGT=results/mcmc_sft/nuim_e3_rdistill_mapcls033_v23; FINAL_FMT="results/eval_${S3}_s%s_ema_det_sel" ;;
  3) S2TR=$D/self_distill/train_e3_nuim_selfdistill.py; S3TR=$D/self_distill/sft_mcmc_selfdistill.py
     S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_selfdistill; S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_selfdistill
     TGT=results/mcmc_sft/nuim_e3_selfdistill_v23; FINAL_FMT="results/eval_${S3}_s%s_ema_det_sel" ;;
  *) die "ARM 은 0~3" ;;
esac
SEEDS=${SEEDS:-"0 1 2"}
EVAL_EXTRA=(cudnn_benchmark=False)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"

exec 7>"results/.chain_percep_arm${ARM}_gpu$G.lock"; flock -n 7 || die "이 GPU 의 갈래 $ARM 체인이 이미 실행 중"
# 작업 폴더 잠금 이름은 레이더 증류 체인과 같은 규칙(results/.rdistill_wd_<폴더>.lock) — 갈래 1 SFT 를 두 체인이 함께 쓰지 않게
lock_dir() { local fd=$1 name=$2; eval "exec $fd>\"results/.rdistill_wd_$name.lock\""; flock -n $fd || die "작업 폴더 $name 를 다른 체인이 쓰는 중"; }
log "=== 인지 갈래 $ARM 본 체인 시작: GPU$G, 시드 [$SEEDS], 학습 허용 $TRAIN, WAIT_TARGETS=${WAIT_TARGETS:-0} ==="

# ---- 사전 검사 ----
if [ "${REQUIRE_PASS:-1}" = 1 ] && [ "$ARM" != 0 ] && [ "${CHAIN_DRYRUN:-0}" != 1 ]; then
    $PY -c "import json,sys; d=json.load(open('results/pilot6k_nusc_s2_decision.json')); sys.exit(0 if '$ARM' in d['passing'] else 1)" \
        || die "갈래 $ARM 이 짧은 시험 판정(results/pilot6k_nusc_s2_decision.json)을 통과하지 않았다(REQUIRE_PASS=0 으로 끌 수 있음 — 사용자 결정 필요)"
fi
for f in $S2TR $S3TR $TE $S1CK tools/select_track_postproc.py tools/nusc_trainsub_eval.py tools/mcmc_sft/gen_mcmc_targets.py \
         tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/ema_to_ckpt.py data/infos/nuscenes_infos_val.pkl \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
{ [ "$ARM" = 1 ] || [ "$ARM" = 2 ]; } && { [ -f "$TCK" ] || die "없음: $TCK"; }
$PY - "$ARM" "$S2TR" "$S3TR" "$TE" "$S1CK" "$TCK" "$S2" "$IT2" "$TGT" <<'PYEOF' || die "config 연결 검사 실패"
import sys
from mmcv import Config
arm, f2, f3, fte, S1CK, TCK, S2, IT2, TGT = sys.argv[1:]
s2, s3, te = Config.fromfile(f2), Config.fromfile(f3), Config.fromfile(fte)
assert s2.load_from.lstrip("./") == S1CK, s2.load_from
assert s2.runner.max_iters == int(IT2) and s2.lr_config.policy == "CosineAnnealing"
assert s3.load_from == f"./results/{S2}/iter_{IT2}_ema.pth", s3.load_from
assert s3.data.train.plan_sft_target_file == f"{TGT}/targets_mcmc.npz", s3.data.train.plan_sft_target_file
assert s3.runner.max_iters == 7032 and s3.optimizer.lr == 2e-6
for c in (s2, s3):
    assert c.model.head.onedecoder_head.task_specific_ffn_norm is True
    if arm in ("1", "2"):
        assert c.model.type == "PerceptionDistillSparseDetector" and c.model.distill_teacher.checkpoint == TCK
        assert c.model.distill_loss.w_map_cls == (0.33 if arm == "2" else 0.02)
    elif arm == "3":
        assert c.model.type == "LanguageSelfDistillSparseDetector" and c.model.distill_teacher.checkpoint == S1CK
    else:
        assert c.model.type == "SparseDetector"
assert te.model.type == "SparseDetector"
assert not any("Points" in p["type"] or "Radar" in p["type"] for p in te.data.test.pipeline)
print(f"[OK] 갈래 {arm} config 연결")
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
wait_file() { while [ ! -f "$1" ]; do log "$2: $1 대기(다른 체인이 만든다) → 10분 뒤 다시 확인"; sleep 600; done; }
det_eval() {  # chain_rdistill_e3_nuim_20261123.sh 와 같음 — 평가 프로세스에만 HIPAD_DAF_DETERMINISTIC=1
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
ema_convert() {
    [ -f "$1/iter_$2_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$1" "$2" --config "$TE" || die "EMA 변환 실패: $1 $2"
}

wd=results/$S2
if [ "$TRAIN" = 1 ] && [ "${WAIT_TARGETS:-0}" != 1 ]; then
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
    # ---- 4)~5) MCMC 정답(레이더 증류 체인과 같은 인자) ----
    DUMP=results/${S2}_ema_plan_scorer/dump_train
    if [ ! -f "$TGT/targets_mcmc.npz" ]; then
        wait_gpu_free
        STAGES=dump_train CFG=$TE CKPT=$wd/iter_${IT2}_ema.pth RESULTS=$out/results.pkl \
            bash scripts/nuscenes/run_plan_scorer.sh "${S2}_ema" || die "train 덤프 실패"
        INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
        mkdir -p results/mcmc_sft
        CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
            --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
            --no_reverse_m 0.05 2>&1 | tee -a "results/mcmc_sft/gen_$(basename $TGT).log" || die "정답 생성 실패"
        [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
    fi
elif [ "$TRAIN" = 1 ]; then
    wait_file "$TGT/targets_mcmc.npz" "정답 파일"
fi

# ---- 6)~7b) 시드별 ----
for s in $SEEDS; do
    wd=results/${S3}_s$s
    out=$(printf "$FINAL_FMT" "$s")
    if [ "$TRAIN" = 1 ]; then
        if [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ]; then log "SFT 시드 $s 학습 이미 완료 — 건너뜀"; else
            wait_gpu_free
            lock_dir 9 "${S3}_s$s"
            run_train $S3TR "$wd" --seed "$s" || die "SFT 시드 $s 학습 실패"
            [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ] || die "SFT 시드 $s 체크포인트 없음"
        fi
        ema_convert "$wd" $IT3
    else
        wait_file "$out/planning_nusc.json" "갈래 $ARM 시드 $s 최종 평가"   # 갈래 0·1: 이미 있거나 다른 체인이 만든다
    fi
    ck=$wd/iter_${IT3}_ema.pth
    [ -f "$ck" ] || die "체크포인트 없음: $ck"
    sel=$out/splat_rescore_trainsel
    if [ ! -f "$out/planning_nusc.json" ]; then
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
        wait_gpu_free
        det_eval $TE "$ck" "$out" "${SELOPT[@]}" || die "최종 평가 실패: $out"
        $PY tools/eval_nusc_planning.py $TE "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
    fi
    [ "$(cat "$sel/checkpoint.txt")" = "$(realpath "$ck")" ] || die "splat 선택 체크포인트 != 평가 체크포인트 ($sel/checkpoint.txt)"
    read -r -a SELOPT < "$sel/cfg_options.txt"
    # ---- 7b) 추적 후처리 train 선택 → val 적용(기존 평가 폴더는 고치지 않고 옆 폴더 <out>_trksel 에 쓴다) ----
    TS=${out}_trksel
    if [ ! -f "$TS/tracking_trainsel.json" ]; then
        if [ ! -f "$TS/trainsub/meta.json" ]; then
            wait_gpu_free
            ( export HIPAD_DAF_DETERMINISTIC=1
              $PY tools/nusc_trainsub_eval.py infer $TE "$ck" --out "$TS/trainsub" --scene_stride 4 --cfg-options "${SELOPT[@]}" ) \
                2>&1 | tee -a "$TS.log" || die "추적 선택 train 추론 실패: $TS"
        fi
        if [ ! -f "$TS/trainsub/track_sel/selection.json" ]; then
            CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $PY tools/select_track_postproc.py select --dir "$TS/trainsub" --checkpoint "$ck" \
                --workers "${TRACK_WORKERS:-8}" 2>&1 | tee -a "$TS.log" || die "추적 후처리 선택 실패: $TS"
        fi
        [ "$(cat "$TS/trainsub/track_sel/checkpoint.txt")" = "$(realpath "$ck")" ] || die "추적 선택 체크포인트 != 평가 체크포인트"
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $PY tools/select_track_postproc.py apply $TE "$out/results.pkl" \
            --selection "$TS/trainsub/track_sel/selection.json" --out "$TS" --ref_dir "$out" 2>&1 | tee -a "$TS.log" \
            || die "추적 설정 val 적용 실패: $TS"
    fi
    log "갈래 $ARM 시드 $s 완료: $out (+ $TS/tracking_trainsel.json)"
done

# ---- 8) 요약(모든 시드가 끝났을 때만) ----
ALL="0 1 2"
for s in $ALL; do o=$(printf "$FINAL_FMT" "$s"); [ -f "${o}_trksel/tracking_trainsel.json" ] || { log "시드 $s 가 아직 — 요약은 다른 체인이 끝난 뒤"; exit 0; }; done
SUM=results/${S3}_3seed_det_sel_trksel_summary.txt
$PY - "$S3" "$ALL" "$FINAL_FMT" "$ARM" > "$SUM" <<'PYEOF' || die "요약 실패"
import ast, glob, json, os, sys, numpy as np
S3, seeds, fmt, arm = sys.argv[1], sys.argv[2].split(), sys.argv[3], sys.argv[4]
def last_metrics(d):
    logs = sorted(glob.glob(f"{d}/eval_*.log"), key=os.path.getmtime)
    for line in reversed(open(logs[-1]).read().splitlines()):
        if line.startswith("{'mAP'"):
            return ast.literal_eval(line)
    raise RuntimeError(f"지표 줄 없음: {logs[-1]}")
dirs = [fmt % s for s in seeds]
P = [json.load(open(f"{d}/planning_nusc.json")) for d in dirs]
M = [last_metrics(d) for d in dirs]
T = [json.load(open(f"{d}_trksel/tracking_trainsel.json")) for d in dirs]
print(f"갈래 {arm} {S3} 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore + train 선택 추적 후처리")
sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {sd(v):.4f} 시드별 {[round(float(x), 4) for x in v]}")
for k in ("mAP", "NDS", "mATE", "mASE", "mAOE", "mAVE", "mAAE", "mAP_normal", "ped_crossing", "divider", "boundary",
          "tracking/amota", "tracking/amotp", "tracking_raw/amota", "tracking_raw/amotp", "car_min_ade_err"):
    v = np.array([m[k] for m in M]); print(f"{k}(기본 추적 설정) 평균 {v.mean():.4f} 표준편차 {sd(v):.4f} 시드별 {[round(float(x), 4) for x in v]}")
for k in ("amota", "amotp", "ids"):
    v = np.array([t["metrics"][k] for t in T]); print(f"tracking_trainsel/{k} 평균 {v.mean():.4f} 표준편차 {sd(v):.4f} 시드별 {[round(float(x), 4) for x in v]}")
print("시드별 train 선택 추적 설정:", [t["choice"] for t in T])
print("비교(같은 절차 3 시드 평균, 기본 추적 설정): 현 LaQ-AD 최종 mAP .4248 NDS .5339 지도 .5548 AMOTA .4022 AMOTP 1.276 L2 .4911 / "
      "HiP-AD 논문 .424 / .535 / .571 / .406")
PYEOF
cat "$SUM"
log "=== 완료 ==="
