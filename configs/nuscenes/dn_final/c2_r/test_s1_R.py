# 수정(2026-12-03): C2-R 평가 config — ../map_gap_gate/test_s1_B.py + 같은 모듈(DN 끔). 새 파일.
_base_ = ["../map_gap_gate/test_s1_B.py"]
custom_imports = dict(imports=["tools.c2_r_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2R", det_denoising=dict(enabled=False), c2r=dict(level=2))))
