#!/bin/bash
# 수정(2026-12-03): 새 파일 — 장면 경계 시간 상태 이월 수정의 nuScenes val 영향 측정(보고 전용, 재선택·재튜닝 없음).
#   배포 평가(results/eval_prevfinal_m0_ema_det_sel, reeval_det_prevfinal_20261112.sh sel)와 같은 규약:
#   결정적 커널(HIPAD_DAF_DETERMINISTIC=1) + cudnn_benchmark=False + 같은 체크포인트 + 같은 splat 선택 cfg_options(기존 파일 그대로).
#   다른 점은 config 하나: test_e3_nuim_scenereset.py(= test_e3_nuim.py + reset_bank_on_scene_change=True).
# 사용: setsid nohup bash scripts/nuscenes/eval_scene_reset_20261203.sh <GPU> > results/eval_scene_reset_20261203.log 2>&1 < /dev/null &
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
G=${1:?GPU 번호}
[ "$G" = 1 ] && die "GPU1 금지(CARLA)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
export HIPAD_DAF_DETERMINISTIC=1
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim_scenereset.py
CK=results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth
SEL=results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel/cfg_options.txt
read -r -a SELOPT < "$SEL"
out=results/eval_prevfinal_m0_ema_det_sel_scenereset
[ -e "$out" ] && die "$out 이 이미 있다 — 덮어쓰지 않음"
check_gpu 12
run_eval "$TEST" "$CK" "$out" "${SELOPT[@]}" cudnn_benchmark=False || die "평가 실패: $out"
$PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "계획 평가 실패: $out"
log "===== 완료: $(tr -d '\n ' < "$out/planning_nusc.json" | cut -c1-300)"
