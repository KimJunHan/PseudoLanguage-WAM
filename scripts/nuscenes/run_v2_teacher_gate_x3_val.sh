#!/bin/bash
# 수정(2026-10-29): 사용자 지시 "게이트 3.0 val 평가" — run_v2_teacher_gate_scale_diag.sh 와 같은 방식(1단계 ckpt, 평가 때만 배율, 검출·지도만), x3 만.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
S1=hipad_nusc_laq_v2_teacher_stage1
wait_gpu 20 "게이트 x3 val 평가"
run_eval configs/nuscenes/v2_teacher/stage1/test.py "results/$S1/latest.pth" "evaluation/${S1}_gate_x3" \
    model.head.onedecoder_head.qwen_token_attn.eval_gate_scale=3.0 \
    evaluation.eval_mode.with_tracking=False || log "게이트 x3 val 평가 실패"
log "게이트 x3 val 평가 종료"
