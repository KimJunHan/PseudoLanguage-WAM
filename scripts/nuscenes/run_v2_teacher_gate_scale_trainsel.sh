#!/bin/bash
# 수정(2026-10-26): 사용자 결정 "재학습 없이 이 체크포인트로 평가를 끝낸다" + "HiP-AD 를 넘도록 교사 가중치를 더" —
#   게이트 배율을 val 이 아닌 **train 28,130 전체**로 고른다(val 튜닝 금지). 학습 없음.
#   후보 x1 / x1.5 / x2 / x3, 검출·지도만(추적 끔). 선택 기준(미리 고정): mAP·NDS·지도 mAP 의 x1 대비 상대 변화 평균이 가장 큰 배율.
#   고른 배율로 val 을 한 번만 채점한다(별도 실행). 출력 evaluation/${S1}_train_gate_x<배율>.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
S1=${S1:-hipad_nusc_laq_v2_teacher_stage1}
CFG=${CFG:-configs/nuscenes/v2_teacher/stage1/test.py}
TR=data/infos/nuscenes_infos_train.pkl
# 수정(2026-10-26): WAIT_PID 미지정 시 kill -0 0(자기 프로세스 그룹)이 늘 성공해 영원히 대기하던 결함 — 지정했을 때만 기다린다
while [ -n "${WAIT_PID:-}" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 120; done   # val 진단(x0·x2)이 끝난 뒤 시작(GPU1 메모리)
# 수정(2026-10-26): 클라우드 GPU 여러 장에 배율을 나눠 돌리도록 SCALES 로 후보 일부만 지정 가능(기본은 종전 4개 전부)
for SC in ${SCALES:-1.0 2.0 1.5 3.0}; do
    wait_gpu 20 "train 게이트 x$SC 평가"
    run_eval "$CFG" "results/$S1/latest.pth" "evaluation/${S1}_train_gate_x$SC" \
        model.head.onedecoder_head.qwen_token_attn.eval_gate_scale=$SC \
        data.test.ann_file=$TR data.test.eval_split=train evaluation.eval_config.ann_file=$TR \
        evaluation.eval_mode.with_tracking=False || log "train 게이트 x$SC 평가 실패"
done
log "train 게이트 배율 선택 평가 종료"
