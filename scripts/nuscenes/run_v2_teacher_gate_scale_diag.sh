#!/bin/bash
# 수정(2026-10-26): 사용자 요청 "교사 토큰 반영 비율을 높여 평가 다시" — 1단계 체크포인트로 평가만(학습 없음), 진단 전용.
#   게이트 배율 x0(교사 끔) / x2(교사 강화)를 평가 때만 적용(qwen_token_attn.eval_gate_scale). x1 은 기존 평가 evaluation/$S1.
#   val 로 배율을 고르면 val 튜닝이므로 판정 수치로 쓰지 않는다. 속도를 위해 검출·지도만(추적 끔).
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
S1=hipad_nusc_laq_v2_teacher_stage1
for SC in 0 2; do
    wait_gpu 20 "게이트 x$SC 평가"
    run_eval configs/nuscenes/v2_teacher/stage1/test.py "results/$S1/latest.pth" "evaluation/${S1}_gate_x$SC" \
        model.head.onedecoder_head.qwen_token_attn.eval_gate_scale=$SC.0 \
        evaluation.eval_mode.with_tracking=False || log "게이트 x$SC 평가 실패"
done
log "게이트 배율 진단 종료"
