# 수정(2026-12-03): C2-RP 2 단계 선별 config. 사전 등록 docs/c2_rp_prereg_20261203.md.
#   = ../map_gap_gate/s2_B.py(기준 2 단계 6,000 iter 관문 레시피, 525 장면) + C2-R 모듈(1 단계와 같은 구성) + 계획 확장(a)(b)(c).
#   디코더 = SparseOneDecoderDNC2RP(DN 끔 = SparseOneDecoder 와 같은 경로, decoder_dn.py enabled=False 통과 확인). load_from 은 스크립트가 준다.
_base_ = ["../map_gap_gate/s2_B.py"]
custom_imports = dict(imports=["tools.c2_rp_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RP", det_denoising=dict(enabled=False),
                                            c2r=dict(level=2, w_occ=1.0, w_mf=1.0), c2rp=dict(w_mfe=1.0, lam_occ=1.0))))
run_name = "c2_rp_s2_RP"
