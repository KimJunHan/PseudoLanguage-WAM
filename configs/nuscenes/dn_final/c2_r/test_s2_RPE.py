# 수정(2026-12-03): C2-R+E 2 단계 평가 config — ./test_s2_RP.py 에서 디코더만 C2-RPE. 새 파일.
_base_ = ["./test_s2_RP.py"]
custom_imports = dict(imports=["tools.c2_re_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RPE", c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03))))
