#!/bin/bash
# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 모두 적용" — chain_frozen_percep_g0_20261110.sh 를 복사해
#   config·실행 이름만 splat 판으로 바꾼 체인(새 파일). 그 밖(단계·인자·재개·동결 검사·GPU 규칙·MAX_RETRY 를 common.sh 전에 정하기)은 같다.
#   바뀐 것: 2단계 train_e3_nuim_frozen_percep_splat.py(나·다), SFT mcmc_sft_frozenpercep_splat/sft_mcmc.py(나·다),
#     평가 test_e3_nuim_splat.py(나 + 가), 실행·출력 이름 …_frozenpercep_splat, 정답 폴더 nuim_e3_ema_frozenpercep_splat_v23.
#   추가(가): 최종 평가 직전, 같은 체크포인트로 **train 분할**(장면 4 개 중 1 개) 추론 기록 → σ_v·λ 선택(tools/select_splat_rescore.py,
#     val 사용 없음) → 고른 값을 --cfg-options 로 평가에 넘긴다. 선택 결과가 "box" 면 종전 rescore 로 평가.
#     train 덤프(MCMC 정답용)는 원 체인처럼 상자 rescore 로 만든다(--cfg-options rescore_mode=box; 확산 잡음은 학습과 같은 splat).
#   ※ 만든 에이전트는 실행하지 않는다. 사용자가 직접(원 체인이 끝난 뒤 또는 GPU 여유가 있을 때):
#     source /home1/irteam/data-vol1/hipad_env.sh
#     setsid nohup bash scripts/nuscenes/chain_frozen_percep_splat_g0_20261110.sh > results/chain_frozen_percep_splat_g0_20261110.log 2>&1 < /dev/null &
#     중지: kill -- -$(cat results/.chain_frozen_percep_splat_g0.pgid)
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
#   출력은 모두 results/ 아래(evaluation/ 에 쓰지 않음): 학습 results/<run>, 평가 results/eval_<run>_ema, 정답 results/mcmc_sft/nuim_e3_ema_frozenpercep_v23.
#   재개: 끝난 단계는 건너뛰고, 학습은 run_train 이 latest.pth 에서 이어 간다(덤프는 샤드 단위 재개). 수치 문제(NaN·fp16 넘침)는
#     run_train 이 재시도하지 않고 멈추며 체인도 멈춘다. 동결 검사 실패(FreezeParamsHook RuntimeError)도 MAX_RETRY(기본 3) 뒤 멈춘다.
#   GPU: GPU0 공용(HIPAD_ALLOW_GPU0=1). 각 GPU 단계 전 여유 VRAM NEED_GB(기본 40 GiB) 이상을 기다린다. GPU0_LOCK=1 이면
#     /tmp/claude-500/gpu0_timing.lock 을 체인 내내 잡는다(기본 0 — 다른 GPU0 시간 측정 작업을 막지 않음).
#   옵션: SEEDS(기본 "0 1 2"), EVAL_S2=1 이면 2단계 EMA 도 평가(기본 0 — 원 체인은 했으나 보고는 최종 단계만).
#   ※ 만든 에이전트는 실행하지 않는다. 사용자가 직접:
#     source /home1/irteam/data-vol1/hipad_env.sh
#     setsid nohup bash scripts/nuscenes/chain_frozen_percep_g0_20261110.sh > results/chain_frozen_percep_g0_20261110.log 2>&1 < /dev/null &
#     중지: kill -- -$(cat results/.chain_frozen_percep_g0.pgid)   (setsid 프로세스 그룹 전체)
# 수정(2026-11-10): 검토 2건 — common.sh 가 MAX_RETRY 기본 20 을 먼저 정하므로 source 전에 3 으로 둔다.
export MAX_RETRY=${MAX_RETRY:-3}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
export CUDA_VISIBLE_DEVICES=0
export HIPAD_ALLOW_GPU0=1
NEED_GB=${NEED_GB:-40}
SEEDS=${SEEDS:-"0 1 2"}
EVAL_S2=${EVAL_S2:-0}
GPU0_LOCK=${GPU0_LOCK:-0}
C=configs/nuscenes/v2_teacher/stage2
CFG_S2=$C/train_e3_nuim_frozen_percep_splat.py  # 수정(2026-11-10): splat 판(나·다)
CFG_SFT=$C/mcmc_sft_frozenpercep_splat/sft_mcmc.py  # 수정(2026-11-10): splat 판(나·다)
TEST=$C/test_e3_nuim_splat.py  # 수정(2026-11-10): splat 판(나 + 가; 가의 σ_v·λ 는 train 선택값을 넘긴다)
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"  # 수정(2026-11-10): 덤프·선택 기록용(원 체인과 같은 상자 rescore)
S1=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep_splat
MAX2=35160
MAXS=7032
DUMP=results/${S2}_ema_plan_scorer/dump_train
TGT=results/mcmc_sft/nuim_e3_ema_frozenpercep_splat_v23

exec 7>"results/.chain_frozen_percep_splat_g0.lock"; flock -n 7 || die "이 체인이 이미 실행 중"
ps -o pgid= $$ | tr -d ' ' > results/.chain_frozen_percep_splat_g0.pgid
log "체인 시작 PID $$ PGID $(cat results/.chain_frozen_percep_splat_g0.pgid)"
if [ "$GPU0_LOCK" = 1 ]; then exec 8>/tmp/claude-500/gpu0_timing.lock; log "GPU0 잠금 대기"; flock 8 || die "GPU0 잠금 실패"; fi
check_gpu 0

# ---- 사전 검사(시작 전 전부)
for f in "$CFG_S2" "$CFG_SFT" "$TEST" "$S1" tools/select_splat_rescore.py models/common/gaussian_splat.py; do [ -f "$f" ] || die "없음: $f"; done
grep -q 'ego_box\[:, X\] += offset \* torch.cos(ego_box\[:, YAW\])' models/head/motion_planning/plan_decoder.py \
    || die "plan_decoder.py 에 rescore 수정이 없다(최종 모델 평가와 같은 소스가 아님)"
grep -q 'get_yaw(plan_reg_cat, self.ego_start_yaw)' models/head/motion_planning/plan_decoder.py || die "plan_decoder.py 에 ego_start_yaw 수정이 없다"
$PY tools/check_frozen_ckpt.py cfg-pair "$CFG_S2" "$CFG_SFT" || die "2단계·SFT 동결 설정 불일치"
# 수정(2026-11-10): 검토 — 나·다 설정(plan_diffusion·plan_splat_loss)이 2단계·SFT splat config 에서 같은지(동결 cfg-pair 검사와 같은 취지)
$PY - "$CFG_S2" "$CFG_SFT" <<'PYEOF' || die "2단계·SFT splat 설정(plan_diffusion·plan_splat_loss) 불일치"
import sys
from mmcv import Config
h = [Config.fromfile(p).model.head.onedecoder_head for p in sys.argv[1:3]]
bad = [k for k in ("plan_diffusion", "plan_splat_loss") if h[0].get(k) != h[1].get(k) or h[0].get(k) is None]
print("[OK] splat 설정 동일" if not bad else f"[불일치] {bad}: {[x.get(bad[0]) for x in h]}")
sys.exit(1 if bad else 0)
PYEOF
got=$($PY -c "from mmcv import Config; c=Config.fromfile('$CFG_SFT'); print(c.data.train.plan_sft_target_file, c.load_from)" 2>/dev/null | tail -1)
[ "$got" = "$TGT/targets_mcmc.npz ./results/$S2/iter_${MAX2}_ema.pth" ] || die "SFT config 정답·load_from 경로 불일치: $got"

frozen_check() {  # $1 학습 config, $2 체크포인트 → 동결 키 = 1단계 EMA 비트 동일
    CUDA_VISIBLE_DEVICES="" $PY tools/check_frozen_ckpt.py ckpt "$1" "$2" --ref "$S1" || die "동결 검사 실패: $2"
}
full_eval() {  # $1 체크포인트, $2 출력 폴더 — 최종 모델 평가와 같은 절차(run_eval 전체 지표 + 계획 채점)
    if [ -f "$2/planning_nusc.json" ]; then log "평가 이미 완료: $2"; return 0; fi
    # 수정(2026-11-10): (가) σ_v·λ 를 train 분할에서 고른다(평가 직전, 같은 체크포인트) → 고른 값을 평가 --cfg-options 로
    local sel="$2/splat_rescore_trainsel"
    # 수정(2026-11-10): 검토 — 건너뛰기는 cfg_options.txt 가 있고 그 선택의 체크포인트(checkpoint.txt)가 $1 과 같을 때만. 다르면 멈춘다.
    if [ -f "$sel/cfg_options.txt" ] && [ "$(cat "$sel/checkpoint.txt" 2>/dev/null)" = "$(realpath "$1")" ]; then
        log "가 선택 이미 완료(같은 체크포인트): $sel"
    else
        [ -f "$sel/cfg_options.txt" ] && die "$sel 의 선택은 다른 체크포인트($(cat "$sel/checkpoint.txt" 2>/dev/null)) 것 — 확인 후 폴더 정리"
        wait_gpu "$NEED_GB" "가 선택 train 기록 $2"
        $PY tools/select_splat_rescore.py dump "$TEST" "$1" --out "$sel" --scene_stride 4 --cfg-options "$BOX" \
            2>&1 | tee -a "$2.splat_sel.log" || die "가 선택 기록 실패: $sel"
        CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$1" \
            2>&1 | tee -a "$2.splat_sel.log" || die "가 선택 실패: $sel"
    fi
    read -r -a SELOPT < "$sel/cfg_options.txt"
    log "가 선택(train): ${SELOPT[*]}"
    wait_gpu "$NEED_GB" "평가 $2"
    run_eval "$TEST" "$1" "$2" "${SELOPT[@]}" || die "평가 실패: $2"
    $PY tools/eval_nusc_planning.py "$TEST" "$2/results.pkl" --out "$2/planning_nusc.json" || die "계획 평가 실패: $2"
}

# ---- 1) 인지 고정 2단계
wd=results/$S2
log "=== 1) 인지 고정 2단계 → $wd ==="
if [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
    wait_gpu "$NEED_GB" "2단계 학습"
    run_train "$CFG_S2" "$wd" || die "2단계 학습 실패"
    [ -f "$wd/iter_$MAX2.pth" ] && [ -f "$wd/ema_iter_$MAX2.pth" ] || die "iter_$MAX2.pth / ema_iter_$MAX2.pth 없음"
fi
[ -f "$wd/iter_${MAX2}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAX2 --config "$CFG_S2" || die "2단계 EMA 변환 실패"
frozen_check "$CFG_S2" "$wd/iter_${MAX2}_ema.pth"
frozen_check "$CFG_S2" "$wd/iter_$MAX2.pth"
if [ "$EVAL_S2" = 1 ]; then full_eval "$wd/iter_${MAX2}_ema.pth" "results/eval_${S2}_ema"; fi

# ---- 2) MCMC 정답용 train 덤프(2단계 EMA) — 원 체인의 중간 단계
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
        2>&1 | tee results/mcmc_sft/gen_nuim_e3_ema_frozenpercep_splat_v23.log || die "정답 생성 실패"
    [ -f "$TGT/targets_mcmc.npz" ] || die "targets_mcmc.npz 없음"
fi

# ---- 4) MCMC SFT 시드별 → 5) 평가
for seed in $SEEDS; do
    name=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_splat_s$seed
    wd=results/$name
    log "=== 4) MCMC SFT 시드 $seed → $wd ==="
    if [ -f "$wd/iter_$MAXS.pth" ] && [ -f "$wd/ema_iter_$MAXS.pth" ]; then log "학습 이미 완료 — 건너뜀"; else
        wait_gpu "$NEED_GB" "SFT 시드 $seed"
        run_train "$CFG_SFT" "$wd" --seed "$seed" || die "SFT 학습 실패: $wd"
        [ -f "$wd/iter_$MAXS.pth" ] && [ -f "$wd/ema_iter_$MAXS.pth" ] || die "iter_$MAXS.pth / ema_iter_$MAXS.pth 없음"
    fi
    [ -f "$wd/iter_${MAXS}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $MAXS --config "$CFG_SFT" || die "EMA 변환 실패: $wd"
    frozen_check "$CFG_SFT" "$wd/iter_${MAXS}_ema.pth"
    log "=== 5) 평가 시드 $seed ==="
    full_eval "$wd/iter_${MAXS}_ema.pth" "results/eval_${name}_ema"
done

# ---- 요약(시드별 + 평균·표본 표준편차)
$PY - $SEEDS <<'PYEOF' | tee results/chain_frozen_percep_splat_g0_20261110_summary.txt
import sys, json, glob, ast, statistics as st
rows = []
for s in sys.argv[1:]:
    d = f"results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep_splat_s{s}_ema"
    p = json.load(open(f"{d}/planning_nusc.json"))
    m = None
    for lg in sorted(glob.glob(f"{d}/eval_*.log")):
        for line in open(lg, errors="ignore"):
            if line.startswith("{'mAP'"):
                m = ast.literal_eval(line.strip())
    if m is None:
        sys.exit(f"{d}: 지표 줄 없음")
    rows.append(dict(seed=s, mAP=m["mAP"], NDS=m["NDS"], map_mAP=m["mAP_normal"], AMOTA=m["tracking/amota"],
                     L2=p["L2"]["avg"], col=p["obj_box_col"]["avg"]))
keys = ["mAP", "NDS", "map_mAP", "AMOTA", "L2", "col"]
print("seed " + " ".join(f"{k:>8s}" for k in keys))
for r in rows:
    print(f"{r['seed']:>4s} " + " ".join(f"{r[k]:8.4f}" for k in keys))
if len(rows) > 1:
    print("mean " + " ".join(f"{st.mean(r[k] for r in rows):8.4f}" for k in keys))
    print("std  " + " ".join(f"{st.stdev(r[k] for r in rows):8.4f}" for k in keys))
print("col = obj_box_col avg(예측 궤적 충돌), map_mAP = mAP_normal, AMOTA = 재연결 tracking/amota")
PYEOF
log "=== 완료 ==="
