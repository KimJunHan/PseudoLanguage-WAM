# 수정(2026-12-03 19:4x): 사용자 "기존 규약으로 바꿔라" — 통합 C2 최종 평가의 기존 순차 규약판. test.py(해시 고정, 장면 초기화판)와 같고 _base_ 만 test_e3_nuim.py.
#   + 같은 디코더·C3-E. 계획 재채점은 사전 고정값(현재 배포와 같은 splat, σ_v 0.0, λ 1.0 — 이 모델에서 고르지 않음).
_base_ = ["../../v2_teacher/stage2/test_e3_nuim.py"]
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.c2_re_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RPE", det_denoising=dict(enabled=False), c2r=dict(level=2, w_occ=1.0, w_mf=1.0), c2rp=dict(w_mfe=1.0, lam_occ=1.0), c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03), plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3), plan_decoder=dict(rescore_mode="splat", splat_sigma_v=0.0, splat_penalty=1.0))))
