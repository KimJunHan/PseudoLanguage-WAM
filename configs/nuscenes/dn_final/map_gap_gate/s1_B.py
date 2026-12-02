# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 R2 + R1 + C1 진행" — 새 config. 사전 등록 docs/nusc_map_gap_audit_20261201.md §7.
#   갈래 B(1단계 보류 장면 관문 기준) = 최종 레시피(언어 + DN + 과제별 FFN/norm(e3) + nuImages R50)를 525 장면 · 6 에폭으로.
#   = ../../v2_teacher/stage1/dn_gate/arm_on.py(언어 + DN, 525 장면, 6 에폭, 1 GPU × 16 × 누적 4) + task_specific_ffn_norm=True.
#   평가 config = ./test_s1_B.py(= ../../v2_teacher/stage1/test_e3_nuim_ddp4.py). custom_imports 는 모든 갈래 같다(B 는 map_gap 모듈을 쓰지 않음).
_base_ = ["../../v2_teacher/stage1/dn_gate/arm_on.py"]
model = dict(head=dict(onedecoder_head=dict(task_specific_ffn_norm=True)))
custom_imports = dict(imports=["tools.map_gap_register"], allow_failed_imports=False)
run_name = "map_gap_gate_s1_B"
