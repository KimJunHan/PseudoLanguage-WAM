#!/bin/bash
# 수정(2026-11-12): 사용자 결정 "둘 다 차례로" 중 (B) 인지 고정 없이 splat 학습(나·다)만 — 2단계 → MCMC SFT 시드 0·1·2 → 결정적 최종 평가(새 파일).
#   chain_frozen_percep_splat_g0_20261110.sh 를 복사해 아래만 바꿨다.
#   (1) config: 2단계 train_e3_nuim_splat.py(= 이전 최종 train_e3_nuim.py + 나·다 블록), SFT mcmc_sft_splat/sft_mcmc.py(= 이전 최종
#       mcmc_sft/sft_mcmc.py + 나·다 + load_from·정답 경로). 동결 없음 → 동결 검사(check_frozen_ckpt) 제거, 대신 "FreezeParamsHook 없음"과
#       "이전 최종 config 대비 전개 차이가 나·다·run_name(SFT 는 + load_from·정답 경로)뿐"을 시작 전에 검사.
#       평가 test_e3_nuim_splat.py(학습과 같은 splat 잡음 + rescore 는 --cfg-options 로 box 또는 train 선택값).
#   (2) 실행·출력 이름: 2단계 hipad_nusc_laq_v2_teacher_stage2_e3_nuim_splat, SFT …_stage3_sft_mcmc_splat_s<시드>, 정답 nuim_e3_ema_splat_v23.
#       2단계 시작점 = 이전 최종과 같은 1단계 EMA(base load_from 상속).
#   (3) 평가 = 결정적 규약(reeval_detdaf_frozenpercep_splat_20261111.sh): 추론에만 HIPAD_DAF_DETERMINISTIC=1 + cudnn_benchmark=False
#       (학습·MCMC 정답용 덤프에는 없음). 체크포인트(2단계 EMA, SFT 시드별 EMA)마다 box / train 선택 splat 두 방식,
#       출력 results/eval_<run>_ema_detdaf_nb_{box,splatsel}.
#   (4) 사용자 "차례로": 2단계 학습은 (A) 체인(ablate_frozen_nosplat_g0_20261112.sh)의 2단계 완료 표식
#       results/.ablate_frozen_nosplat_g0.s2_done 이 생길 때까지 기다린다(5분 간격). 표식이 없고 (A) 잠금이 비어 있으면((A) 가 죽었거나 안 뜸) 멈춘다.
#       시작 직후에는 (A) 가 막 뜨는 중일 수 있어 A_GRACE_S(기본 600 초) 동안은 잠금이 비어도 기다린다.
#       (A) 의 MCMC 단계와는 겹쳐도 된다(둘 다 GPU 단계마다 wait_gpu 로 여유 VRAM 확인).
#   (5) 잠금·pgid·소유 목록은 이 체인 전용, 만들지 않은 폴더는 덮어쓰지 않는다. CHAIN_DRYRUN=1 = 정적 검사·대기 조건 1회 확인 뒤 끝.
#   예상 시간: (A) 2단계 대기(≈12~14 h) 뒤 2단계 35,160 micro-iter ≈ 11~14 h(이전 최종 인지 학습 11.0 h + splat 손실; (A) 의 평가·SFT 와 겹치면 더 느림),
#     체크포인트당 평가 2개 ≈ 3~3.5 h, 덤프 ~0.9 h, SFT 시드당 ~1.6~2 h → 대기 뒤 ≈ 33~38 h.
#   ※ 만든 에이전트는 실행하지 않는다. 사용자가 직접((A) 를 먼저 띄운 뒤):
#     source /home1/irteam/data-vol1/hipad_env.sh
#     CHAIN_DRYRUN=1 bash scripts/nuscenes/ablate_unfrozen_splat_g0_20261112.sh             (건식 실행)
#     setsid nohup bash scripts/nuscenes/ablate_unfrozen_splat_g0_20261112.sh > results/ablate_unfrozen_splat_g0_20261112.log 2>&1 < /dev/null &
#     중지: kill -- -$(cat results/.ablate_unfrozen_splat_g0.pgid)
# ---- 아래는 원 체인 설명(그대로) ----
# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 모두 적용" — chain_frozen_percep_g0_20261110.sh 를 복사해
#   config·실행 이름만 splat 판으로 바꾼 체인(새 파일). 그 밖(단계·인자·재개·동결 검사·GPU 규칙·MAX_RETRY 를 common.sh 전에 정하기)은 같다.
#   추가(가): 최종 평가 직전, 같은 체크포인트로 **train 분할**(장면 4 개 중 1 개) 추론 기록 → σ_v·λ 선택(tools/select_splat_rescore.py,
#     val 사용 없음) → 고른 값을 --cfg-options 로 평가에 넘긴다. 선택 결과가 "box" 면 종전 rescore 로 평가.
#     train 덤프(MCMC 정답용)는 원 체인처럼 상자 rescore 로 만든다(--cfg-options rescore_mode=box; 확산 잡음은 학습과 같은 splat).
#   원 체인: 1단계 EMA → 2단계(1 GPU, 8 × 누적 6, 35,160 micro-iter, EMA) → ema_to_ckpt → train 덤프 → MCMC 정답 v2.3
#     → MCMC SFT(7,032 micro-iter, --seed s) → ema_to_ckpt → 평가 + 계획 채점.
#   재개: 끝난 단계는 건너뛰고, 학습은 run_train 이 latest.pth 에서 이어 간다(덤프는 샤드 단위 재개). 수치 문제(NaN·fp16 넘침)는
#     run_train 이 재시도하지 않고 멈추며 체인도 멈춘다.
#   GPU: GPU0 공용(HIPAD_ALLOW_GPU0=1). 각 GPU 단계 전 여유 VRAM NEED_GB(기본 40 GiB) 이상을 기다린다. GPU0_LOCK=1 이면
#     /tmp/claude-500/gpu0_timing.lock 을 체인 내내 잡는다(기본 0).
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
A_GRACE_S=${A_GRACE_S:-600}  # 수정(2026-11-12): (A) 가 막 뜨는 중일 때 잠금이 비어 있어도 기다리는 시간
C=configs/nuscenes/v2_teacher/stage2
CFG_S2=$C/train_e3_nuim_splat.py  # 수정(2026-11-12): (B) 이전 최종 2단계 + 나·다(동결 없음)
CFG_SFT=$C/mcmc_sft_splat/sft_mcmc.py  # 수정(2026-11-12): (B) 이전 최종 MCMC SFT + 나·다(동결 없음)
REF_S2=$C/train_e3_nuim.py  # 수정(2026-11-12): 이전 최종 2단계 config(차이 검사 기준)
REF_SFT=$C/mcmc_sft/sft_mcmc.py  # 수정(2026-11-12): 이전 최종 MCMC SFT config(차이 검사 기준)
TEST=$C/test_e3_nuim_splat.py  # splat 판(나 + 가; 가의 σ_v·λ 는 train 선택값을 넘긴다)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"  # 덤프·선택 기록·box 평가용(종전 rescore)
EVAL_EXTRA=(cudnn_benchmark=False)  # 수정(2026-11-12): 결정적 평가 규약 — 평가에만
S1=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_splat  # 수정(2026-11-12): 새 실행 이름
SFT_PREFIX=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_splat_s  # 수정(2026-11-12): 새 SFT 이름(config run_name + _s<시드>)
MAX2=35160
MAXS=7032
DUMP=results/${S2}_ema_plan_scorer/dump_train
TGT=results/mcmc_sft/nuim_e3_ema_splat_v23  # 수정(2026-11-12): 새 정답 폴더
GENLOG=results/mcmc_sft/gen_nuim_e3_ema_splat_v23.log
TAG=ablate_unfrozen_splat_g0  # 수정(2026-11-12): 이 체인 전용 잠금·pgid·소유 목록 이름
OWN=results/.$TAG.owned
SUMMARY=results/${TAG}_20261112_summary.txt
A_TAG=ablate_frozen_nosplat_g0  # 수정(2026-11-12): 기다릴 (A) 체인
A_LOCK=results/.$A_TAG.lock
A_DONE=results/.$A_TAG.s2_done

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
# 수정(2026-11-12): (A) 잠금이 잡혀 있는지(잡혀 있으면 0). 공유 잠금 시도 → 곧바로 풀림.
a_running() { [ -e "$A_LOCK" ] && ! flock -n -s "$A_LOCK" true 2>/dev/null; }  # 잠금 파일이 없으면 (A) 미실행(파일을 만들지 않음)

if [ "$DRY" = 0 ]; then
    exec 7>"results/.$TAG.lock"; flock -n 7 || die "이 체인이 이미 실행 중"
    ps -o pgid= $$ | tr -d ' ' > "results/.$TAG.pgid"
    log "체인 시작 PID $$ PGID $(cat "results/.$TAG.pgid")"
    if [ "$GPU0_LOCK" = 1 ]; then exec 8>/tmp/claude-500/gpu0_timing.lock; log "GPU0 잠금 대기"; flock 8 || die "GPU0 잠금 실패"; fi
else
    log "[건식] 잠금·pgid 생성 없음"
    { [ ! -e "results/.$TAG.lock" ] || flock -n "results/.$TAG.lock" true; } || log "[건식] 주의: 이 체인 잠금이 이미 잡혀 있다"  # 파일이 없으면 만들지 않음
fi
check_gpu 0

# ---- 사전 검사(시작 전 전부)
for f in "$CFG_S2" "$CFG_SFT" "$REF_S2" "$REF_SFT" "$TEST" "$S1" tools/select_splat_rescore.py models/common/gaussian_splat.py \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do [ -f "$f" ] || die "없음: $f"; done
grep -q 'ego_box\[:, X\] += offset \* torch.cos(ego_box\[:, YAW\])' models/head/motion_planning/plan_decoder.py \
    || die "plan_decoder.py 에 rescore 수정이 없다(최종 모델 평가와 같은 소스가 아님)"
grep -q 'get_yaw(plan_reg_cat, self.ego_start_yaw)' models/head/motion_planning/plan_decoder.py || die "plan_decoder.py 에 ego_start_yaw 수정이 없다"
# 수정(2026-11-10): 검토 — 나·다 설정(plan_diffusion·plan_splat_loss)이 2단계·SFT splat config 에서 같은지(동결 cfg-pair 검사와 같은 취지)
$PY - "$CFG_S2" "$CFG_SFT" <<'PYEOF' || die "2단계·SFT splat 설정(plan_diffusion·plan_splat_loss) 불일치"
import sys
from mmcv import Config
h = [Config.fromfile(p).model.head.onedecoder_head for p in sys.argv[1:3]]
bad = [k for k in ("plan_diffusion", "plan_splat_loss") if h[0].get(k) != h[1].get(k) or h[0].get(k) is None]
print("[OK] splat 설정 동일" if not bad else f"[불일치] {bad}: {[x.get(bad[0]) for x in h]}")
sys.exit(1 if bad else 0)
PYEOF
# 수정(2026-11-12): (B) = 이전 최종과 "인지 고정 없음"은 같고 splat 학습만 다르다 — 전개 config 차이가 허용 키뿐인지, 동결 훅이 없는지 검사
$PY - "$REF_S2" "$CFG_S2" "$REF_SFT" "$CFG_SFT" <<'PYEOF' || die "(B) config 가 이전 최종과 나·다 이외에서 다르다(또는 동결 훅이 있다)"
import sys
from mmcv import Config
def flat(x, p=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(flat(v, f"{p}.{k}" if p else str(k)))
    else:
        out[p] = x
    return out
SPLAT = ("model.head.onedecoder_head.plan_diffusion.noise_mode", "model.head.onedecoder_head.plan_diffusion.splat_sigma",
         "model.head.onedecoder_head.plan_splat_loss.")
ok = True
for ref, new, extra in ((sys.argv[1], sys.argv[2], ()), (sys.argv[3], sys.argv[4], ("load_from", "data.train.plan_sft_target_file"))):
    cn = Config.fromfile(new)
    a, b = flat(Config.fromfile(ref)._cfg_dict.to_dict()), flat(cn._cfg_dict.to_dict())
    diff = sorted(k for k in set(a) | set(b) if a.get(k, "<없음>") != b.get(k, "<없음>"))
    bad = [k for k in diff if not (k.startswith(SPLAT) or k == "run_name" or k in extra)]
    hooks = [h.get("type") for h in cn.get("custom_hooks", [])]
    if bad or "FreezeParamsHook" in hooks:
        ok = False
    print(f"{new}: 차이 {len(diff)} 개, 허용 밖 {bad}, 훅 {hooks}")
sys.exit(0 if ok else 1)
PYEOF
got=$($PY -c "from mmcv import Config; c=Config.fromfile('$CFG_SFT'); print(c.data.train.plan_sft_target_file, c.load_from)" 2>/dev/null | tail -1)
[ "$got" = "$TGT/targets_mcmc.npz ./results/$S2/iter_${MAX2}_ema.pth" ] || die "SFT config 정답·load_from 경로 불일치: $got"
got=$($PY -c "from mmcv import Config; c=Config.fromfile('$CFG_S2'); print(c.run_name, c.load_from); print(Config.fromfile('$CFG_SFT').run_name)" 2>/dev/null | tail -2 | tr '\n' ' ')
[ "$got" = "$S2 ./$S1 ${SFT_PREFIX%_s} " ] || die "run_name·2단계 시작점 불일치: $got"  # 수정(2026-11-12): 시작점 = 이전 최종과 같은 1단계 EMA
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
# 수정(2026-11-12): 출력 경로 소유 확인(없으면 등록, 남의 것이면 멈춤)
EVAL_NAMES="$S2"; for s in $SEEDS; do EVAL_NAMES="$EVAL_NAMES $SFT_PREFIX$s"; done
for p in "results/$S2" "results/${S2}_ema_plan_scorer" "$TGT" "$GENLOG" "$SUMMARY"; do claim "$p"; done
for s in $SEEDS; do claim "results/$SFT_PREFIX$s"; done
for n in $EVAL_NAMES; do for m in box splatsel; do
    claim "results/eval_${n}_ema_detdaf_nb_$m"; claim "results/eval_${n}_ema_detdaf_nb_$m.splat_sel.log"; done; done

# 수정(2026-11-12): (A) 2단계 완료 대기 — 2단계 학습이 남아 있을 때만
wait_a() {
    local t0; t0=$(date +%s)
    while : ; do
        if [ -f "$A_DONE" ]; then log "(A) 2단계 완료 표식: $(cat "$A_DONE")"; return 0; fi
        if ! a_running; then
            [ -f "$A_DONE" ] && continue   # 잠금 확인 사이에 끝났을 수 있음
            if [ "$DRY" = 1 ]; then log "[건식] (A) 잠금 비어 있음·표식 없음 — 실제 실행이면 A_GRACE_S=$A_GRACE_S 초 뒤 멈춤"; return 0; fi
            [ $(( $(date +%s) - t0 )) -ge "$A_GRACE_S" ] && die "(A) 체인($A_LOCK)이 돌고 있지 않고 2단계 완료 표식($A_DONE)도 없다 — (A) 확인 후 재시작"
            log "(A) 잠금 비어 있음 — 시작 유예 중(${A_GRACE_S} 초 안)"
        else
            [ "$DRY" = 1 ] && { log "[건식] (A) 실행 중·2단계 미완 — 실제 실행이면 대기"; return 0; }
            log "(A) 2단계 대기 중(표식 $A_DONE 없음) → 5분 뒤"
        fi
        sleep 300
    done
}
wd=results/$S2
if [ "$DRY" = 1 ]; then
    if [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ]; then log "[건식] 2단계 이미 완료"; else wait_a; fi
    log "[건식] 정적 검사 통과 — 여기서 끝(GPU 사용 없음)"; exit 0
fi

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

# ---- 1) 인지 고정 없는 splat 2단계
log "=== 1) 인지 고정 없는 splat 2단계 → $wd ==="
if [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
    wait_a  # 수정(2026-11-12): 사용자 "차례로" — (A) 2단계 완료 뒤 시작
    wait_gpu "$NEED_GB" "2단계 학습"
    run_train "$CFG_S2" "$wd" || die "2단계 학습 실패"
    [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ] || die "iter_$MAX2.pth / ema_iter_$MAX2.pth 없음"
fi
[ -f "$wd/iter_${MAX2}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAX2 --config "$CFG_S2" || die "2단계 EMA 변환 실패"
# 수정(2026-11-12): 동결 없음 → frozen_check 제거
log "=== (B) 2단계 완료 ==="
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
    $PY tools/plan_scorer/dump_plan_feats.py "$TEST" "$wd/iter_${MAX2}_ema.pth" --split train --out "$DUMP" --workers 8 --cfg-options "$BOX" \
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
