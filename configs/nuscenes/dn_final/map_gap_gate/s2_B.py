# 수정(2026-12-01): 사용자 결정 "R2 — 지도 전용 키 lr 보호(가장 먼저)" — 새 config. 사전 등록 docs/nusc_map_gap_audit_20261201.md §7.
#   2단계 6,000 iter 관문 기준 갈래 = ../lang_ensmap_gate/arm_base.py(언어 2단계 1 GPU, 8 × 누적 6, 본 학습 35,160 iter 와 같은 lr 곡선의 처음 6,000)에서
#   (1) 학습 표본 = 525 장면(판정 175 장면 제외, 1단계 관문과 같은 분할), (2) 시작 가중치 = 갈래 B 1단계 관문 체크포인트(시드별, 스크립트가
#   --cfg-options load_from=... 로 준다; 여기 값이 남아 있으면 즉시 실패하도록 없는 경로로 둔다)만 바꾼다.
#   평가 = ../../v2_teacher/stage2/test_e3_nuim.py(EMA 6000 → tools/ema_to_ckpt.py).
_base_ = ["../lang_ensmap_gate/arm_base.py"]
data = dict(train=dict(ann_file="results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl"))
load_from = "SET_BY_SCRIPT/stage1_B_ckpt.pth"
run_name = "map_gap_gate_s2_B"
