# 수정(2026-12-03): C2-RP 2 단계 평가 config — 기준 2 단계 평가(../../v2_teacher/stage2/test_e3_nuim.py) + 같은 모듈(DN 끔). 새 파일.
_base_ = ["../../v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.c2_rp_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RP", det_denoising=dict(enabled=False),
                                            c2r=dict(level=2), c2rp=dict(lam_occ=1.0))))
