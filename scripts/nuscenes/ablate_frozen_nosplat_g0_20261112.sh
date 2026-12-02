#!/bin/bash
# 수정(2026-11-12): 사용자 결정 "둘 다 차례로" 중 (A) 인지 고정만(splat 학습 없음) — 2단계 → MCMC SFT 시드 0·1·2 → 결정적 최종 평가(새 파일).
#   chain_frozen_percep_splat_g0_20261110.sh(가장 완전한 체인)를 복사해, 학습 레시피는 인지 고정 원 체인 chain_frozen_percep_g0_20261110.sh 와
#   같게(2단계 train_e3_nuim_frozen_percep.py, SFT mcmc_sft_frozenpercep/sft_mcmc.py, 덤프 test_e3_nuim.py — 나·다 없음) 되돌리고 아래만 바꿨다.
#   (1) 2단계 = 11-10 에 멈춘 results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep(latest.pth → iter_3516.pth)에서 재개.
#       시작 전 검사: latest → iter_3516.pth, ema_iter_3516.pth 있음, iter_3516 보다 뒤 체크포인트 없음, 폴더의 저장 config 와 현재 config 전개 결과 동일.
#       (그 뒤 바뀐 소스 3개 — unified_decoder.py·plan_decoder.py·plan_diffusion_map.py, docs/selective_gaussian_splatting_20261110.diff — 는
#        기본값(segment 잡음·box rescore·plan_splat_loss None)에서 종전과 비트 동일이라 재개 레시피 불변.)
#   (2) 평가 = 결정적 규약(reeval_detdaf_frozenpercep_splat_20261111.sh 와 같음): 추론에만 HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False.
#       학습·MCMC 정답용 train 덤프에는 넣지 않는다. 체크포인트마다 두 방식:
#         box      = rescore_mode=box(이전 rescore) — 출력 results/eval_<run>_ema_detdaf_nb_box
#         splatsel = train 분할(scene_stride 4)에서 σ_v·λ 선택(tools/select_splat_rescore.py, val 사용 없음) 뒤 그 설정 — …_detdaf_nb_splatsel
#       test config 는 test_e3_nuim.py(학습과 같은 segment 잡음). 선택 결과 cfg_options.txt 가 rescore_mode 를 직접 정하므로 splat 전용 test config 불필요.
#       2단계 EMA 도 두 방식으로 평가(EVAL_S2 기본 1) — 기존 수치(2단계 0.518/0.633/0.602, MCMC 0.500/0.587)와 비교용.
#   (3) 2단계 학습·EMA 변환·동결 검사가 끝나면 표식 results/.ablate_frozen_nosplat_g0.s2_done 을 쓴다 → (B) 체인이 이것을 기다려 2단계를 시작.
#   (4) 잠금·pgid 파일은 이 체인 전용. 같은 폴더를 쓰는 원 체인(chain_frozen_percep_g0_20261110.sh)이 동시에 돌지 못하게 그 잠금도 비차단으로 잡는다.
#       이 체인이 만들지 않은 폴더는 덮어쓰지 않는다(소유 목록 results/.ablate_frozen_nosplat_g0.owned; 예외 = (1) 의 검사를 통과한 2단계 폴더 인수).
#   (5) CHAIN_DRYRUN=1: 정적 검사 + 대기·소유 조건 1회 확인 뒤 끝(잠금·폴더·표식 생성 없음, GPU 사용 없음).
#   예상 시간(GPU0 단독 기준): 2단계 남은 31,644 micro-iter ≈ 12~14 h, 체크포인트당 평가 2개 ≈ 3~3.5 h(선택 기록 ~0.4 h + val 평가 ~1.5 h × 2),
#     train 덤프 ~0.9 h, 정답 생성 ~1 분, SFT 시드당 ~1.6 h → 합계 ≈ 33~36 h. (B) 2단계와 겹치는 동안은 더 느려진다.
#   ※ 만든 에이전트는 실행하지 않는다. 사용자가 직접:
#     source /home1/irteam/data-vol1/hipad_env.sh
#     CHAIN_DRYRUN=1 bash scripts/nuscenes/ablate_frozen_nosplat_g0_20261112.sh            (건식 실행)
#     setsid nohup bash scripts/nuscenes/ablate_frozen_nosplat_g0_20261112.sh > results/ablate_frozen_nosplat_g0_20261112.log 2>&1 < /dev/null &
#     중지: kill -- -$(cat results/.ablate_frozen_nosplat_g0.pgid)
# ---- 아래는 원 체인 설명(그대로) ----
# 수정(2026-11-10): 사용자 결정 "인지 고정" — nuScenes 인지 고정 2단계 → MCMC SFT 시드 0·1·2 → 최종 평가 체인(GPU0, 새 파일).
#   원 체인(그대로 따름):
#     1단계 EMA(results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth)
#     → 2단계 configs/nuscenes/v2_teacher/stage2/train_e3_nuim.py(1 GPU, 8 × 누적 6, 35,160 micro-iter, EMA) → tools/ema_to_ckpt.py
#     → train 덤프(EMA, tools/plan_scorer/dump_plan_feats.py --split train; 원본은 run_plan_scorer.sh STAGES=dump_train)
#     → MCMC 정답 생성 v2.3(tools/mcmc_sft/gen_mcmc_targets.py, results/mcmc_sft/nuim_e3_ema_v23/meta.json 의 인자 그대로)
#     → MCMC SFT(mcmc_sft/sft_mcmc.py, 7,032 micro-iter, --seed s) → ema_to_ckpt → 평가(test_e3_nuim.py, rescore 수정 소스, 전체 지표) + 계획 채점.
#   이 체인: 2단계·SFT config 만 인지 고정판(train_e3_nuim_frozen_percep.py, mcmc_sft_frozenpercep/sft_mcmc.py)으로 바꾸고,
#     각 EMA 체크포인트의 동결 키가 1단계 EMA 와 비트 동일한지 tools/check_frozen_ckpt.py 로 확인한다(어긋나면 멈춤).
#   재개: 끝난 단계는 건너뛰고, 학습은 run_train 이 latest.pth 에서 이어 간다(덤프는 샤드 단위 재개). 수치 문제(NaN·fp16 넘침)는
#     run_train 이 재시도하지 않고 멈추며 체인도 멈춘다. 동결 검사 실패(FreezeParamsHook RuntimeError)도 MAX_RETRY(기본 3) 뒤 멈춘다.
#   GPU: GPU0 공용(HIPAD_ALLOW_GPU0=1). 각 GPU 단계 전 여유 VRAM NEED_GB(기본 40 GiB) 이상을 기다린다. GPU0_LOCK=1 이면
#     /tmp/claude-500/gpu0_timing.lock 을 체인 내내 잡는다(기본 0 — 다른 GPU0 시간 측정 작업을 막지 않음).
# 수정(2026-11-10): 검토 2건 — common.sh 가 MAX_RETRY 기본 20 을 먼저 정하므로 source 전에 3 으로 둔다.
export MAX_RETRY=${MAX_RETRY:-3}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # 수정(2026-11-12): 재평가 스크립트와 같이 GPU 번호를 PCI 순서로 고정
export CUDA_VISIBLE_DEVICES=0
export HIPAD_ALLOW_GPU0=1
unset HIPAD_DAF_DETERMINISTIC  # 수정(2026-11-12): 결정적 커널은 평가 추론에만(det_run) — 학습·덤프 환경에는 없게
NEED_GB=${NEED_GB:-40}
SEEDS=${SEEDS:-"0 1 2"}
EVAL_S2=${EVAL_S2:-1}  # 수정(2026-11-12): 2단계 EMA 도 두 방식으로 평가(기존 2단계 수치와 비교)
GPU0_LOCK=${GPU0_LOCK:-0}
DRY=${CHAIN_DRYRUN:-0}  # 수정(2026-11-12): 건식 실행
case "$DRY" in 0|1) ;; *) die "CHAIN_DRYRUN=$DRY (0 또는 1)" ;; esac
C=configs/nuscenes/v2_teacher/stage2
CFG_S2=$C/train_e3_nuim_frozen_percep.py  # 수정(2026-11-12): (A) 인지 고정만 — 원 체인 config(나·다 없음)
CFG_SFT=$C/mcmc_sft_frozenpercep/sft_mcmc.py  # 수정(2026-11-12): (A) 원 체인 SFT config(나·다 없음)
TEST=$C/test_e3_nuim.py  # 수정(2026-11-12): 학습과 같은 segment 잡음; rescore 방식은 --cfg-options 로(box 또는 train 선택값)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"  # 선택 기록·box 평가용(종전 rescore)
EVAL_EXTRA=(cudnn_benchmark=False)  # 수정(2026-11-12): 결정적 평가 규약(reeval_detdaf_frozenpercep_splat_20261111.sh) — 평가에만
S1=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep  # 수정(2026-11-12): 원 체인 실행 이름 그대로(멈춘 폴더에서 재개)
SFT_PREFIX=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_s  # 수정(2026-11-12): config 의 run_name 과 같은 SFT 이름
MAX2=35160
MAXS=7032
RESUME_ITER=3516  # 수정(2026-11-12): 멈춘 2단계의 마지막 체크포인트
DUMP=results/${S2}_ema_plan_scorer/dump_train
TGT=results/mcmc_sft/nuim_e3_ema_frozenpercep_v23
GENLOG=results/mcmc_sft/gen_nuim_e3_ema_frozenpercep_v23.log
TAG=ablate_frozen_nosplat_g0  # 수정(2026-11-12): 이 체인 전용 잠금·pgid·소유 목록·표식 이름
OWN=results/.$TAG.owned
S2_DONE=results/.$TAG.s2_done
SUMMARY=results/${TAG}_20261112_summary.txt

# 수정(2026-11-12): 사용자 요구 "만들지 않은 폴더는 덮어쓰지 않는다" — 소유 목록(실제 경로 한 줄씩). 없는 경로만 새로 등록한다.
claim() {
    local p; p=$(realpath -m "$1")
    grep -qxF "$p" "$OWN" 2>/dev/null && return 0
    [ -e "$p" ] && die "$1 이 이미 있고 이 체인($TAG)이 만든 것이 아니다 — 덮어쓰지 않음"
    [ "$DRY" = 1 ] && { log "[건식] 새로 만들 경로: $1"; return 0; }
    echo "$p" >> "$OWN"
}
# 수정(2026-11-12): 결정적 평가 규약 — 결정적 커널 스위치를 이 명령(부분 셸)에만 켠다(학습·덤프에는 새지 않음).
det_run() { ( export HIPAD_DAF_DETERMINISTIC=1; "$@" ); }

if [ "$DRY" = 0 ]; then
    exec 7>"results/.$TAG.lock"; flock -n 7 || die "이 체인이 이미 실행 중"
    # 수정(2026-11-12): 같은 2단계·SFT·정답 폴더를 쓰는 원 체인과 동시 실행 금지(그 잠금 파일은 덧붙이기로 열어 내용 불변)
    exec 6>>"results/.chain_frozen_percep_g0.lock"; flock -n 6 || die "원 체인 chain_frozen_percep_g0_20261110.sh 가 실행 중 — 같은 폴더를 쓴다"
    ps -o pgid= $$ | tr -d ' ' > "results/.$TAG.pgid"
    log "체인 시작 PID $$ PGID $(cat "results/.$TAG.pgid")"
    if [ "$GPU0_LOCK" = 1 ]; then exec 8>/tmp/claude-500/gpu0_timing.lock; log "GPU0 잠금 대기"; flock 8 || die "GPU0 잠금 실패"; fi
else
    log "[건식] 잠금·pgid 생성 없음"
    { [ ! -e "results/.$TAG.lock" ] || flock -n "results/.$TAG.lock" true; } || log "[건식] 주의: 이 체인 잠금이 이미 잡혀 있다"  # 파일이 없으면 만들지 않음
    { [ ! -e results/.chain_frozen_percep_g0.lock ] || flock -n results/.chain_frozen_percep_g0.lock true; } || log "[건식] 주의: 원 체인 잠금이 잡혀 있다(실행 시 멈춤)"
fi
check_gpu 0

# ---- 사전 검사(시작 전 전부)
for f in "$CFG_S2" "$CFG_SFT" "$TEST" "$S1" tools/select_splat_rescore.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do [ -f "$f" ] || die "없음: $f"; done
grep -q 'ego_box\[:, X\] += offset \* torch.cos(ego_box\[:, YAW\])' models/head/motion_planning/plan_decoder.py \
    || die "plan_decoder.py 에 rescore 수정이 없다(최종 모델 평가와 같은 소스가 아님)"
grep -q 'get_yaw(plan_reg_cat, self.ego_start_yaw)' models/head/motion_planning/plan_decoder.py || die "plan_decoder.py 에 ego_start_yaw 수정이 없다"
$PY tools/check_frozen_ckpt.py cfg-pair "$CFG_S2" "$CFG_SFT" || die "2단계·SFT 동결 설정 불일치"
# 수정(2026-11-12): (A) 는 splat 학습이 없어야 한다 — 2단계·SFT·평가 config 모두 segment 잡음·plan_splat_loss 없음·box rescore 기본
$PY - "$CFG_S2" "$CFG_SFT" "$TEST" <<'PYEOF' || die "(A) config 에 splat 설정이 들어 있다"
import sys
from mmcv import Config
bad = []
for p in sys.argv[1:4]:
    h = Config.fromfile(p).model.head.onedecoder_head
    if h.get("plan_splat_loss") is not None: bad.append(f"{p}: plan_splat_loss")
    if (h.get("plan_diffusion") or {}).get("noise_mode", "segment") != "segment": bad.append(f"{p}: noise_mode")
    if (h.get("plan_decoder") or {}).get("rescore_mode", "box") != "box": bad.append(f"{p}: rescore_mode")
print("[OK] (A) splat 설정 없음" if not bad else f"[불일치] {bad}")
sys.exit(1 if bad else 0)
PYEOF
got=$($PY -c "from mmcv import Config; c=Config.fromfile('$CFG_SFT'); print(c.data.train.plan_sft_target_file, c.load_from)" 2>/dev/null | tail -1)
[ "$got" = "$TGT/targets_mcmc.npz ./results/$S2/iter_${MAX2}_ema.pth" ] || die "SFT config 정답·load_from 경로 불일치: $got"
for s in $SEEDS; do  # 수정(2026-11-12): SFT 폴더 이름이 config run_name 과 맞는지
    [ "$($PY -c "from mmcv import Config; print(Config.fromfile('$CFG_SFT').run_name)" 2>/dev/null | tail -1)_s$s" = "$SFT_PREFIX$s" ] || die "SFT run_name 불일치"
done
# 수정(2026-11-12): 결정적 커널 스위치 확인(이 검사 프로세스에만 켬)
HIPAD_DAF_DETERMINISTIC=1 $PY - <<'PYEOF' || die "결정적 커널 스위치 확인 실패"
import os, sys
sys.path.insert(0, ".")
import torch
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1 → 결정적 확장 import")
PYEOF

# 수정(2026-11-12): (1) 멈춘 2단계 폴더 인수 검사 — 이 체인 소유가 아니면 재개 조건을 모두 확인한 뒤에만 소유 목록에 넣는다.
wd=results/$S2
if ! grep -qxF "$(realpath -m "$wd")" "$OWN" 2>/dev/null; then
    [ -d "$wd" ] || die "재개할 2단계 폴더 없음: $wd"
    [ "$(readlink "$wd/latest.pth")" = "iter_$RESUME_ITER.pth" ] || die "$wd/latest.pth → $(readlink "$wd/latest.pth") (기대 iter_$RESUME_ITER.pth)"
    [ -f "$wd/iter_$RESUME_ITER.pth" ] && [ -f "$wd/ema_iter_$RESUME_ITER.pth" ] || die "iter_$RESUME_ITER.pth / ema_iter_$RESUME_ITER.pth 없음(EMA 재개 불가)"
    extra=$(ls "$wd" | grep -E '^(ema_)?iter_[0-9]+(_ema)?\.pth$' | grep -vxE "(ema_)?iter_$RESUME_ITER\.pth" || true)
    [ -z "$extra" ] || die "$wd 에 iter_$RESUME_ITER 이외 체크포인트가 있다: $extra"
    saved=$wd/${S2}_$(basename "$CFG_S2")
    [ -f "$saved" ] || die "저장 config 없음: $saved"
    $PY - "$saved" "$CFG_S2" <<'PYEOF' || die "현재 config 가 멈춘 2단계의 저장 config 와 다르다 — 재개하면 레시피가 바뀐다"
import sys
from mmcv import Config
def norm(p):
    d = Config.fromfile(p)._cfg_dict.to_dict()
    for k in ("work_dir", "gpu_ids", "seed", "resume_from", "auto_resume", "device", "deterministic"):
        d.pop(k, None)
    return d
a, b = norm(sys.argv[1]), norm(sys.argv[2])
print("[OK] 저장 config = 현재 config(전개 결과)" if a == b else "[불일치] 저장 config ≠ 현재 config")
sys.exit(0 if a == b else 1)
PYEOF
    if [ "$DRY" = 0 ]; then realpath -m "$wd" >> "$OWN"; log "2단계 폴더 인수(재개 조건 통과): $wd"; else log "[건식] 2단계 폴더 재개 조건 통과: $wd (iter_$RESUME_ITER)"; fi
else
    # 이미 이 체인 소유(재시작) — latest 가 있으면 같은 N 의 EMA 파일이 있어야 한다
    if [ -L "$wd/latest.pth" ]; then n=$(readlink "$wd/latest.pth" | sed -E 's/^iter_([0-9]+)\.pth$/\1/')
        [ -f "$wd/ema_iter_$n.pth" ] || die "$wd/ema_iter_$n.pth 없음(EMA 재개 불가)"; fi
fi
# 수정(2026-11-12): 나머지 출력 경로 소유 확인(없으면 등록, 남의 것이면 멈춤)
EVAL_NAMES="$S2"; for s in $SEEDS; do EVAL_NAMES="$EVAL_NAMES $SFT_PREFIX$s"; done
for p in "results/${S2}_ema_plan_scorer" "$TGT" "$GENLOG" "$SUMMARY" "$S2_DONE"; do claim "$p"; done
for s in $SEEDS; do claim "results/$SFT_PREFIX$s"; done
for n in $EVAL_NAMES; do for m in box splatsel; do
    claim "results/eval_${n}_ema_detdaf_nb_$m"; claim "results/eval_${n}_ema_detdaf_nb_$m.splat_sel.log"; done; done
if [ "$DRY" = 1 ]; then
    [ -f "$S2_DONE" ] && log "[건식] 2단계 완료 표식 있음: $(cat "$S2_DONE")" || log "[건식] 2단계 완료 표식 없음(정상 — 2단계 재개 필요)"
    log "[건식] 정적 검사 통과 — 여기서 끝(GPU 사용 없음)"; exit 0
fi

frozen_check() {  # $1 학습 config, $2 체크포인트 → 동결 키 = 1단계 EMA 비트 동일
    CUDA_VISIBLE_DEVICES="" $PY tools/check_frozen_ckpt.py ckpt "$1" "$2" --ref "$S1" || die "동결 검사 실패: $2"
}
# 수정(2026-11-12): 평가 두 방식(box / train 선택 splat), 둘 다 결정적 규약. full_eval(원 체인) 을 나눈 것.
eval_box() {  # $1 체크포인트, $2 출력 폴더
    if [ -f "$2/planning_nusc.json" ]; then log "평가 이미 완료: $2"; return 0; fi
    wait_gpu "$NEED_GB" "평가(box) $2"
    det_run run_eval "$TEST" "$1" "$2" "$BOX" "${EVAL_EXTRA[@]}" || die "평가 실패: $2"
    $PY tools/eval_nusc_planning.py "$TEST" "$2/results.pkl" --out "$2/planning_nusc.json" || die "계획 평가 실패: $2"
    log "평가(box) 완료 $2: $(tr -d '\n ' < "$2/planning_nusc.json" | cut -c1-160)"
}
eval_splatsel() {  # $1 체크포인트, $2 출력 폴더 — (가) σ_v·λ 를 train 분할에서 고른다(평가 직전, 같은 체크포인트)
    if [ -f "$2/planning_nusc.json" ]; then log "평가 이미 완료: $2"; return 0; fi
    local sel="$2/splat_rescore_trainsel"
    # 수정(2026-11-10): 검토 — 건너뛰기는 cfg_options.txt 가 있고 그 선택의 체크포인트(checkpoint.txt)가 $1 과 같을 때만. 다르면 멈춘다.
    if [ -f "$sel/cfg_options.txt" ] && [ "$(cat "$sel/checkpoint.txt" 2>/dev/null)" = "$(realpath "$1")" ]; then
        log "가 선택 이미 완료(같은 체크포인트): $sel"
    else
        [ -f "$sel/cfg_options.txt" ] && die "$sel 의 선택은 다른 체크포인트($(cat "$sel/checkpoint.txt" 2>/dev/null)) 것 — 확인 후 폴더 정리"
        wait_gpu "$NEED_GB" "가 선택 train 기록 $2"
        det_run $PY tools/select_splat_rescore.py dump "$TEST" "$1" --out "$sel" --scene_stride 4 --cfg-options "$BOX" \
            2>&1 | tee -a "$2.splat_sel.log" || die "가 선택 기록 실패: $sel"
        CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$1" \
            2>&1 | tee -a "$2.splat_sel.log" || die "가 선택 실패: $sel"
    fi
    read -r -a SELOPT < "$sel/cfg_options.txt"
    log "가 선택(train): ${SELOPT[*]}"
    wait_gpu "$NEED_GB" "평가(splatsel) $2"
    det_run run_eval "$TEST" "$1" "$2" "${SELOPT[@]}" "${EVAL_EXTRA[@]}" || die "평가 실패: $2"
    $PY tools/eval_nusc_planning.py "$TEST" "$2/results.pkl" --out "$2/planning_nusc.json" || die "계획 평가 실패: $2"
    log "평가(splatsel) 완료 $2: $(tr -d '\n ' < "$2/planning_nusc.json" | cut -c1-160)"
}
eval_both() {  # $1 체크포인트, $2 실행 이름
    eval_box "$1" "results/eval_${2}_ema_detdaf_nb_box"
    eval_splatsel "$1" "results/eval_${2}_ema_detdaf_nb_splatsel"
}

# ---- 1) 인지 고정 2단계(재개)
log "=== 1) 인지 고정 2단계(splat 학습 없음, iter_$RESUME_ITER 에서 재개) → $wd ==="
if [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
    wait_gpu "$NEED_GB" "2단계 학습"
    run_train "$CFG_S2" "$wd" || die "2단계 학습 실패"
    [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ] || die "iter_$MAX2.pth / ema_iter_$MAX2.pth 없음"
fi
[ -f "$wd/iter_${MAX2}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAX2 --config "$CFG_S2" || die "2단계 EMA 변환 실패"
frozen_check "$CFG_S2" "$wd/iter_${MAX2}_ema.pth"
frozen_check "$CFG_S2" "$wd/iter_$MAX2.pth"
# 수정(2026-11-12): (B) 체인이 기다리는 표식 + 로그 줄
[ -f "$S2_DONE" ] || echo "$(date '+%F %T') $(realpath "$wd/iter_${MAX2}_ema.pth")" > "$S2_DONE"
log "=== (A) 2단계 완료 — 표식 $S2_DONE ==="
if [ "$EVAL_S2" = 1 ]; then eval_both "$wd/iter_${MAX2}_ema.pth" "$S2"; fi

# ---- 2) MCMC 정답용 train 덤프(2단계 EMA) — 원 체인의 중간 단계(결정적 커널 없음)
log "=== 2) train 덤프 → $DUMP ==="
mkdir -p "$(dirname "$DUMP")"
if [ -f "$DUMP/manifest.json" ] && $PY - "$DUMP" <<'PYEOF'
import sys, json, os
d = sys.argv[1]; m = json.load(open(f"{d}/manifest.json"))
sys.exit(0 if all(os.path.exists(f"{d}/shard_{k:04d}.npz") for k in range(len(m["shards"]))) else 1)
PYEOF
then log "덤프 이미 완료"; else
    wait_gpu "$NEED_GB" "train 덤프"
    $PY tools/plan_scorer/dump_plan_feats.py "$TEST" "$wd/iter_${MAX2}_ema.pth" --split train --out "$DUMP" --workers 8 \
        2>&1 | tee -a "$(dirname "$DUMP")/dump_train.log" || die "train 덤프 실패"
fi

# ---- 3) MCMC 정답 생성(CPU, 원 v2.3 인자)
log "=== 3) MCMC 정답 → $TGT ==="
if [ -f "$TGT/targets_mcmc.npz" ]; then log "정답 이미 있음"; else
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info data/infos/nuscenes_infos_train.pkl --out "$TGT" \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 --no_reverse_m 0.05 \
        2>&1 | tee "$GENLOG" || die "정답 생성 실패"
    [ -f "$TGT/targets_mcmc.npz" ] || die "targets_mcmc.npz 없음"
fi

# ---- 4) MCMC SFT 시드별 → 5) 평가
for seed in $SEEDS; do
    name=$SFT_PREFIX$seed
    wd=results/$name
    log "=== 4) MCMC SFT 시드 $seed → $wd ==="
    if [ -f "$wd/iter_$MAXS.pth" ] && [ -f "$wd/ema_iter_$MAXS.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
        wait_gpu "$NEED_GB" "SFT 시드 $seed"
        run_train "$CFG_SFT" "$wd" --seed "$seed" || die "SFT 학습 실패: $wd"
        [ -f "$wd/iter_$MAXS.pth" ] && [ -f "$wd/ema_iter_$MAXS.pth" ] || die "iter_$MAXS.pth / ema_iter_$MAXS.pth 없음"
    fi
    [ -f "$wd/iter_${MAXS}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXS --config "$CFG_SFT" || die "EMA 변환 실패: $wd"
    frozen_check "$CFG_SFT" "$wd/iter_${MAXS}_ema.pth"
    log "=== 5) 평가 시드 $seed (box + train 선택 splat, 결정적) ==="
    eval_both "$wd/iter_${MAXS}_ema.pth" "$name"
done

# ---- 요약(2단계 EMA + 시드별 + 평균·표본 표준편차, 두 방식)
# 수정(2026-11-12): 방식별(box/splatsel)·2단계 행 추가, 선택값 표시
$PY - "$S2" "$SFT_PREFIX" "$EVAL_S2" $SEEDS <<'PYEOF' | tee "$SUMMARY"
import sys, json, glob, ast, os, statistics as st
s2, pre, evs2, seeds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
keys = ["mAP", "NDS", "map_mAP", "AMOTA", "L2", "col"]
def row(name, mode):
    d = f"results/eval_{name}_ema_detdaf_nb_{mode}"
    p = json.load(open(f"{d}/planning_nusc.json"))
    m = None
    for lg in sorted(glob.glob(f"{d}/eval_*.log")):
        for line in open(lg, errors="ignore"):
            if line.startswith("{'mAP'"):
                m = ast.literal_eval(line.strip())
    if m is None:
        sys.exit(f"{d}: 지표 줄 없음")
    sel = "box"
    f = f"{d}/splat_rescore_trainsel/cfg_options.txt"
    if os.path.exists(f):
        sel = " ".join(x.split(".")[-1] for x in open(f).read().split())
    return dict(mAP=m["mAP"], NDS=m["NDS"], map_mAP=m["mAP_normal"], AMOTA=m["tracking/amota"],
                L2=p["L2"]["avg"], col=p["obj_box_col"]["avg"], sel=sel)
for mode in ("box", "splatsel"):
    print(f"## rescore = {mode} (결정적 커널 + cudnn_benchmark=False)")
    print("ckpt       " + " ".join(f"{k:>8s}" for k in keys) + "  선택")
    if evs2 == "1":
        r = row(s2, mode); print(f"{'2단계EMA':10s} " + " ".join(f"{r[k]:8.4f}" for k in keys) + f"  {r['sel']}")
    rows = []
    for s in seeds:
        r = row(f"{pre}{s}", mode); rows.append(r)
        print(f"{'MCMC s' + s:10s} " + " ".join(f"{r[k]:8.4f}" for k in keys) + f"  {r['sel']}")
    if len(rows) > 1:
        print(f"{'MCMC mean':10s} " + " ".join(f"{st.mean(r[k] for r in rows):8.4f}" for k in keys))
        print(f"{'MCMC std':10s} " + " ".join(f"{st.stdev(r[k] for r in rows):8.4f}" for k in keys))
print("col = obj_box_col avg(예측 궤적 충돌), map_mAP = mAP_normal, AMOTA = 재연결 tracking/amota")
PYEOF
log "=== 완료 ==="
