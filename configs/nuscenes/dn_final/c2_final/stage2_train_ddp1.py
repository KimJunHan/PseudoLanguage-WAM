# 수정(2026-12-03): 통합 C2 최종 2 단계(GPU 1 장 판). 새 파일. = ../lang/stage2/train_ddp1.py + C2-RPE 디코더(C2-R+E 장면 + 계획 확장:
#   질의 장면 키 주입·MeanFlow 자차 궤적 사전·E 신뢰도 미래 점유 재채점) + C3-E 계획 확산(선택적 잡음 = E·ε1 구조). 시작 = 통합 1 단계 최종 EMA.
_base_ = ["../lang/stage2/train_ddp1.py"]
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.c2_re_register"], allow_failed_imports=False)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderDNC2RPE", det_denoising=dict(enabled=False), c2r=dict(level=2, w_occ=1.0, w_mf=1.0), c2rp=dict(w_mfe=1.0, lam_occ=1.0), c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03), plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3))))
load_from = "./results/hipad_nusc_c2final_stage1_final_ema.pth"
run_name = "hipad_nusc_c2final_stage2_ddp1"
