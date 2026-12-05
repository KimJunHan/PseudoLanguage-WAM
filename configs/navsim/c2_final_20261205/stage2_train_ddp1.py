# 수정(2026-12-05): 사용자 결정(12-05) NAVSIM 현 교사 C2 최종 2 단계 — 새 파일. 사전 등록 docs/c2_final_navsim_prereg_20261205.md.
#   = ../v2_teacher/stage2/train_e3_nuim_gtfilt_vz0_b32.py(현재 NAVSIM 2 단계: 1 GPU, batch 8 × 누적 6, 129,060 iter, lr 2e-5·계획 ×10)
#   + nuScenes c2_final/stage2 와 같은 C2-RPE(질의 장면 키·MeanFlow 자차 궤적 사전·E 신뢰도 미래 점유 재채점, w_mfe 1·λ_occ 1) + C3-E(e_floor 0.3).
#   DN 끔(nuScenes 2 단계와 같음: DN 은 motion 과제와 함께 쓰지 않는 1 단계 학습 전용, state_dict 같음). NAVSIM 차이: 8 시점·NAVSIM 확산 정규화·ego_status 4.
#   시작 = 이 사슬 1 단계 최종 EMA.
_base_ = ["../v2_teacher/stage2/train_e3_nuim_gtfilt_vz0_b32.py"]
custom_imports = dict(imports=["tools.c2_navsim_register"], allow_failed_imports=False)
c2_geom = "results/ggs_20261201/teacher_geom_navtrain.npz"
c2_calib = "results/ggs_20261201/calib_teacher_geom.json"
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPENavsim",
    det_denoising=dict(enabled=False),
    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom=c2_geom, calib=c2_calib),
    c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03),
    c2rp=dict(w_mfe=1.0, lam_occ=1.0, ego_status_dim=4),
    c2rp_navsim=dict(t_fut=8, norm_offset=(32.0, -1.0), norm_scale=(34.0, 24.0)),
    plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3))))
load_from = "./results/hipad_navsim_c2final_stage1_final_ema.pth"
run_name = "hipad_navsim_c2final_stage2_ddp1"
