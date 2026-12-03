# 수정(2026-12-03): 사용자 결정 "C2 갈래에 장거리 정지 물체 추가" — 새 config. 사전 등록 docs/c2_longstatic_prereg_20261203.md.
#   갈래 S = ../map_gap_gate/s1_B.py(언어 + DN + e3, 525 장면, 6 에폭) + C2-LS 교사 Gaussian 사전(teacher_mode=shuffle).
_base_ = ["../map_gap_gate/s1_B.py"]
custom_imports = dict(imports=["tools.c2_ls_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNTeacherPrior",
    teacher_prior=dict(teacher_mode="shuffle", donor_file="results/nusc_map_gap_gate_20261201/teacher_derangement_s20261201.json"),
)))
run_name = "c2_ls_s1_LS_S"
