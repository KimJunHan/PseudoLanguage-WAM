# 수정(2026-12-03): C2-R+E(EntON) 1 단계 선별 config — ./s1_R.py(C2-R, 같은 레시피·같은 Collect)에서 디코더만 C2-RE. 사전 등록 docs/c2_re_prereg_20261203.md.
_base_ = ["./s1_R.py"]
custom_imports = dict(imports=["tools.c2_re_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RE", c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03))))
run_name = "c2_re_s1_RE"
