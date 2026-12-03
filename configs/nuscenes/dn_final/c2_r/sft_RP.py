# 수정(2026-12-03): C2-RP MCMC SFT — ./sft_B.py 와 같고 디코더만 C2-RP(s2_RP.py 와 같은 모듈 설정). 새 파일.
_base_ = ["./sft_B.py"]
custom_imports = dict(imports=["tools.c2_rp_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RP", det_denoising=dict(enabled=False),
                                            c2r=dict(level=2, w_occ=1.0, w_mf=1.0), c2rp=dict(w_mfe=1.0, lam_occ=1.0))))
run_name = "c2_rp_sft_RP"
