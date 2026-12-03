# 수정(2026-12-03): C2-LS 평가 config — ../map_gap_gate/test_s1_B.py + 같은 교사 사전(teacher_mode=shuffle). 새 파일.
_base_ = ["../map_gap_gate/test_s1_B.py"]
custom_imports = dict(imports=["tools.c2_ls_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNTeacherPrior",
    det_denoising=dict(enabled=False),   # 평가: DN 끔(DN 은 학습 전용, state_dict 같음 — test_s1_B 의 일반 디코더와 같은 추론 경로)
    teacher_prior=dict(teacher_mode="shuffle", donor_file="results/nusc_map_gap_gate_20261201/teacher_derangement_s20261201.json"),
)))
