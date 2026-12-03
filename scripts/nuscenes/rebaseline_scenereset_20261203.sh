#!/bin/bash
# 수정(2026-12-03): 새 파일 — 장면 경계 초기화 규약(사용자 16:4x 승인) 아래 배포 nuScenes 학생(MCMC SFT EMA s0–2)·B2D 개방 루프 재기준.
#   새 조정 없음: train 쪽 선택은 등록 절차 그대로 다시 실행하고, 고른 값을 val 에 1 회 적용. 문서 docs/nusc_scene_leak_check_20261203.md §7.
#   하위 명령(각각 한 GPU 작업, 실행은 사본으로):
#     splat <s> <G>     : splat 재채점 선택 train 기록(scene_stride 4, rescore box) + select(CPU) → $REB/eval_m<s>_sel/splat_rescore_trainsel
#     valdep <s> <G>    : 배포 splat 설정(기존 cfg_options) 그대로 val 추론·평가 → $REB/eval_m<s>_dep   (요청 (1))
#     valsel <s> <G>    : 새로 고른 splat 설정으로 val 추론·평가 → $REB/eval_m<s>_sel   (새 설정 = 배포 설정이면 valdep 결과를 그대로 연결)
#     dump <s> <G> <split> : 교사 재선택 머리·선택 스택 입력 전수 기록(dump_full_reset.py, 예측 지도 같이 기록)
#     b2d <name> <G>    : B2D 개방 루프 val(name = sft|grpo)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source /home1/irteam/data-vol1/src/HiP-AD_refactor/scripts/common.sh
set -e
set -o pipefail
REB=results/rebaseline_scenereset_20261203
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim_scenereset.py
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
CMD=${1:?명령}; shift
ck_of() { echo "results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s$1/iter_7032_ema.pth"; }
setgpu() {
    [ "$1" = 1 ] && die "GPU1 금지(CARLA)"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1
    [ "$1" = 0 ] && export HIPAD_ALLOW_GPU0=1
    export HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=.
    check_gpu 0
}
case "$CMD" in
splat)
    s=$1; setgpu $2; ck=$(ck_of $s); sel=$REB/eval_m${s}_sel/splat_rescore_trainsel
    mkdir -p $sel
    $PY tools/select_splat_rescore.py dump "$TEST" "$ck" --out "$sel" --scene_stride 4 --cfg-options "$BOX" || die "splat dump s$s"
    CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$ck" || die "splat select s$s"
    log "splat s$s 선택: $(cat $sel/cfg_options.txt) (배포: $(cat results/eval_prevfinal_m${s}_ema_det_sel/splat_rescore_trainsel/cfg_options.txt))"
    ;;
valdep)
    s=$1; setgpu $2; ck=$(ck_of $s); out=$REB/eval_m${s}_dep
    [ -e "$out/planning_nusc.json" ] && die "$out 이미 있음"
    read -r -a SELOPT < results/eval_prevfinal_m${s}_ema_det_sel/splat_rescore_trainsel/cfg_options.txt
    run_eval "$TEST" "$ck" "$out" "${SELOPT[@]}" cudnn_benchmark=False || die "valdep s$s"
    $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "plan s$s"
    log "valdep s$s 완료"
    ;;
valsel)
    s=$1; setgpu $2; ck=$(ck_of $s); out=$REB/eval_m${s}_sel; sel=$out/splat_rescore_trainsel
    [ -f $sel/cfg_options.txt ] || die "splat 선택 없음 s$s"
    [ -e "$out/planning_nusc.json" ] && die "$out 이미 있음"
    if cmp -s $sel/cfg_options.txt results/eval_prevfinal_m${s}_ema_det_sel/splat_rescore_trainsel/cfg_options.txt; then
        dep=$REB/eval_m${s}_dep
        [ -f $dep/planning_nusc.json ] || die "새 선택 = 배포 설정인데 valdep 결과 없음 s$s"
        for f in results.pkl planning_nusc.json metrics_summary.json; do ln -sfn "$(realpath $dep/$f)" $out/$f; done
        echo "새 splat 선택 = 배포 설정 → valdep 결과 연결(같은 계산)" > $out/LINKED_FROM_DEP.txt
        log "valsel s$s = valdep 연결"
    else
        read -r -a SELOPT < $sel/cfg_options.txt
        run_eval "$TEST" "$ck" "$out" "${SELOPT[@]}" cudnn_benchmark=False || die "valsel s$s"
        $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" || die "plan s$s"
        log "valsel s$s 완료"
    fi
    ;;
dump)
    s=$1; setgpu $2; sp=$3; ck=$(ck_of $s); o=$REB/rerank/dump_s${s}_$sp
    [ -f $o/dump.pt ] && die "$o 이미 있음"
    mkdir -p $o
    extra=()
    [ "$sp" = train ] && extra=(--ref_splat $REB/eval_m${s}_sel/splat_rescore_trainsel/dump.pt)
    $PY tools/rebaseline_scenereset/dump_full_reset.py "$TEST" "$ck" --split $sp --seed_dir $REB/eval_m${s}_sel --out $o --workers 4 \
        --map_out $REB/selstack/nusc_map/map_s${s}_$sp.npz "${extra[@]}" || die "dump s$s $sp"
    log "dump s$s $sp 완료"
    ;;
b2d)
    name=$1; setgpu $2
    case $name in
        sft) ck=results/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0/iter_35212_ema.pth ;;
        grpo) ck=results/b2d_grpo_20261112/runs/full_s0/final_ema.pth ;;
        *) die "b2d name $name" ;;
    esac
    out=$REB/b2d/$name; [ -e "$out/plan_b2d.json" ] && die "$out 이미 있음"
    run_eval configs/b2d/v2_teacher/stage2/test_e3_nuim_scenereset.py "$ck" "$out" cudnn_benchmark=False || die "b2d $name"
    $PY tools/b2d/summarize_openloop_plan.py "$out/results.pkl" --out "$out/plan_b2d.json" || die "b2d 요약 $name"
    log "b2d $name 완료: $(tr -d '\n ' < $out/plan_b2d.json)"
    ;;
*) die "명령 $CMD" ;;
esac
