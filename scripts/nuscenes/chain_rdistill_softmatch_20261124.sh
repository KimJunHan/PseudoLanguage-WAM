#!/bin/bash
# 수정(2026-11-24): 사용자 지시 "증류 헝가리안 정합의 분류 비용을 교사 확률 가중 합으로 바꾼 갈래(지도·검출)의 본 체인" — 새 스크립트.
#   scripts/nuscenes/chain_rdistill_e3_nuim_20261123.sh 를 복사해 바꾼 것:
#     (a) config = radar_distill/{train_e3_nuim_rdistill_softmatch,sft_mcmc_rdistill_softmatch}.py(학생 래퍼 SoftMatchPerceptionDistillSparseDetector,
#         그 밖 설정·가중치 0.66/0.45/0.02/0.36 동일), 작업 폴더·결과 이름(S2·S3·정답 폴더)에 softmatch.
#     (b) 7b) train 부분집합 추적 후처리 선택(scripts/nuscenes/chain_percep_arm_20261124.sh 의 7b 와 같은 방식):
#         같은 EMA·7) 의 rescore 설정으로 train 부분집합(scene_stride 4) 추론 → tools/select_track_postproc.py select → val 최종 results.pkl 에 apply
#         → <최종 폴더>_trksel/tracking_trainsel.json. 8) 요약에 7b) 지표 포함.
#     (c) GPU 인자 0/1/3 허용(GPU0 은 HIPAD_ALLOW_GPU0=1, GPU3 은 덤프 도구 허용 플래그 PLAN_SCORER_ALLOW_GPU=3 을 이 스크립트가 넣는다),
#         GPU2 는 CARLA 전용이라 거부. 체인 잠금 이름·작업 폴더 잠금 이름이 기존 체인과 다르다(이름에 softmatch).
#   1)~8) 절차는 기존 체인과 같다: 1) 2단계 35,160 iter 2) EMA 변환 3) 2단계 EMA val 결정적 평가 + 계획 평가 4) MCMC 정답용 train 덤프
#     5) 정답 생성(v2.3 인자) 6) MCMC SFT 시드별 7,032 iter → EMA 7) train 선택 splat rescore → val 결정적 평가 + 계획 평가 7b) 위 8) 3 시드 요약.
#   설계·근거·확인 기준: docs/nusc_softmatch_distill_20261124.md. 기동은 독립 검토 2회 + 사용자 승인 뒤.
#   사용(실행 중 편집 금지 → 실행마다 사본):
#     cp scripts/nuscenes/chain_rdistill_softmatch_20261124.sh results/chain_rdistill_softmatch.run_$(date +%m%d_%H%M).sh
#     GPU=1 SEEDS="0 1" setsid nohup bash results/chain_rdistill_softmatch.run_<시각>.sh >> results/cloud_gpu1_rdistill_softmatch.log 2>&1 < /dev/null &
#     병렬 시드(다른 GPU): GPU=3 SEEDS="2" WAIT_TARGETS=1 setsid nohup bash <사본> >> results/cloud_gpu3_rdistill_softmatch_s2.log 2>&1 < /dev/null &
#   CHAIN_DRYRUN=1 이면 사전 검사만 하고 끝낸다(GPU 를 쓰지 않음). 끝난 단계는 건너뛰고(재개), 실패하면 멈춘다(건너뛰기·무시 없음).
G=${GPU:-1}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -e
set -o pipefail

case "$G" in
  1) ;;
  0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || die "GPU0 은 HIPAD_ALLOW_GPU0=1 필요" ;;
  3) export PLAN_SCORER_ALLOW_GPU=3 ;;   # tools/plan_scorer/dump_plan_feats.py 의 GPU3 허용 플래그(다른 도구는 단일 GPU 번호면 허용)
  *) die "GPU$G 는 지원 안 함(0·1·3 만; GPU2 는 CARLA 전용)" ;;
esac

D=configs/nuscenes/v2_teacher/stage2/radar_distill
S2TR=$D/train_e3_nuim_rdistill_softmatch.py
S3TR=$D/sft_mcmc_rdistill_softmatch.py
TE=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
S1CK=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
TCK=results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill_softmatch
S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill_softmatch
IT2=35160; IT3=7032
TGT=results/mcmc_sft/nuim_e3_rdistill_softmatch_v23
SEEDS=${SEEDS:-"0 1 2"}
EVAL_EXTRA=(cudnn_benchmark=False)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"

exec 7>"results/.chain_rdistill_softmatch_gpu$G.lock"; flock -n 7 || die "이 GPU 의 softmatch 증류 체인이 이미 실행 중"
lock_dir() { local fd=$1 name=$2; eval "exec $fd>\"results/.rdistill_wd_$name.lock\""; flock -n $fd || die "작업 폴더 $name 를 다른 체인이 쓰는 중"; }
log "=== 레이더 교사 증류(교사 확률 정합) 체인 시작: GPU$G, 시드 [$SEEDS], WAIT_TARGETS=${WAIT_TARGETS:-0}, DRYRUN=${CHAIN_DRYRUN:-0} ==="
[ "${CHAIN_DRYRUN:-0}" = 1 ] || check_gpu 0

# ---- 사전 검사(GPU 없이) ----
for f in $S2TR $S3TR $TE $S1CK $TCK configs/nuscenes/token_radar/e3_nuim/stage1/train.py \
         models/distill/perception_distill.py models/distill/soft_match.py tools/softmatch_distill_register.py \
         data/infos/nuscenes_fusion_infos_train.pkl data/infos/nuscenes_infos_val.pkl \
         tools/mcmc_sft/gen_mcmc_targets.py tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/ema_to_ckpt.py \
         tools/select_track_postproc.py tools/nusc_trainsub_eval.py scripts/nuscenes/run_plan_scorer.sh \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
CUDA_VISIBLE_DEVICES="" $PY - "$S2TR" "$S3TR" "$TE" "$S1CK" "$TCK" "$S2" "$IT2" "$TGT" <<'PYEOF' || die "config 연결 검사 실패"
import sys
from mmcv import Config
f2, f3, fte, S1CK, TCK, S2, IT2, TGT = sys.argv[1:]
s2, s3, te = Config.fromfile(f2), Config.fromfile(f3), Config.fromfile(fte)   # custom_imports → tools.softmatch_distill_register
from mmdet.models import DETECTORS
cls = DETECTORS.get("SoftMatchPerceptionDistillSparseDetector")
assert cls is not None and cls.__module__.endswith("models.distill.soft_match"), cls
base2 = Config.fromfile(f2.replace("_softmatch", ""))
for c in (s2, s3):
    assert c.model.type == "SoftMatchPerceptionDistillSparseDetector", c.model.type
    dl = c.model.distill_loss
    assert (dl.w_det_cls, dl.w_det_box, dl.w_map_cls, dl.w_map_line) == (0.66, 0.45, 0.02, 0.36), dl
    assert dl.det_topk == 100 and dl.map_topk == 50 and dl.layers == "all"
    assert c.model.distill_teacher.checkpoint == TCK and c.model.distill_teacher.num_stream_groups == c.optimizer_config.cumulative_iters == 6
    assert c.data.train.type == "NuScenes3DFusionDataset" and c.data.train.ann_file.endswith("nuscenes_fusion_infos_train.pkl")
    assert any(p["type"] == "LoadRadarPointsMultiSweeps" for p in c.data.train.pipeline)
    assert c.model.head.onedecoder_head.task_specific_ffn_norm is True
    assert list(c.data.train.data_aug_conf["rot3d_range"]) == [0, 0], c.data.train.data_aug_conf
# 2단계: 레이더 증류 2단계와 다른 것은 model.type·run_name·custom_imports 뿐
def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + str(k) + "."))
        else:
            out[p + str(k)] = v
    return out
a, b = flat(base2._cfg_dict.to_dict()), flat(s2._cfg_dict.to_dict())
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
assert diff == ["custom_imports.imports", "model.type", "run_name"], diff
assert s2.load_from.lstrip("./") == S1CK.lstrip("./"), s2.load_from
assert s2.runner.max_iters == int(IT2)
assert s3.load_from == f"./results/{S2}/iter_{IT2}_ema.pth", s3.load_from
assert s3.data.train.plan_sft_target_file == f"{TGT}/targets_mcmc.npz"
assert s3.runner.max_iters == 7032 and s3.optimizer.lr == 2e-6
assert te.model.type == "SparseDetector"
assert not any("Points" in p["type"] or "Radar" in p["type"] for p in te.data.test.pipeline), te.data.test.pipeline
print("[OK] config 연결·클래스 등록")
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
        mkdir -p results/mcmc_sft
        CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
            --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
            --no_reverse_m 0.05 2>&1 | tee -a "results/mcmc_sft/gen_nuim_e3_rdistill_softmatch_v23.log" || die "정답 생성 실패"
        [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
    fi
fi

# ---- 6)~7b) MCMC SFT 시드별 학습·최종 평가·추적 후처리 선택 ----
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
        log "시드 $s rescore 설정: ${SELOPT[*]}"
        wait_gpu_free
        det_eval $TE "$ck" "$out" "${SELOPT[@]}" || die "최종 평가 실패: $out"
        $PY tools/eval_nusc_planning.py $TE "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
    fi
    [ "$(cat "$sel/checkpoint.txt")" = "$(realpath "$ck")" ] || die "splat 선택 체크포인트 != 평가 체크포인트 ($sel/checkpoint.txt)"
    read -r -a SELOPT < "$sel/cfg_options.txt"
    # ---- 7b) 추적 후처리 train 선택 → val 적용(평가 폴더는 고치지 않고 옆 폴더 <out>_trksel 에 쓴다) ----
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
    log "시드 $s 완료: $out (+ $TS/tracking_trainsel.json)"
done

# ---- 8) 요약(모든 시드가 끝났을 때만) ----
ALL="0 1 2"
for s in $ALL; do [ -f "results/eval_${S3}_s${s}_ema_det_sel_trksel/tracking_trainsel.json" ] || { log "시드 $s 가 아직 — 요약은 다른 체인이 끝난 뒤"; exit 0; }; done
SUM=results/${S3}_3seed_det_sel_trksel_summary.txt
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
T = [json.load(open(f"{d}_trksel/tracking_trainsel.json")) for d in dirs]
print(f"{S3} 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore + train 선택 추적 후처리")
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
      "레이더 토큰 최종 .4290 / .5467 / .5729 / .4241 / 1.277 / HiP-AD 논문 .424 / .535 / .571 / .406")
PYEOF
cat "$SUM"
log "=== 완료 ==="
