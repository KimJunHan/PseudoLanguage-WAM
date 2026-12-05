# 수정(2026-12-05): NAVSIM 현 교사 C2 최종 평가·덤프 config — 새 파일. = ../v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py(현재 NAVSIM 덤프·평가 config)
#   + 같은 C2-RPE·C3-E. 기준 재채점 = 현재 NAVSIM 배포와 같은 box(config 기본값 그대로, 이 모델에서 고르지 않음). DN 끔(학습 전용, GT 입력 없음).
#   교사 기하 = navtrain(MCMC·선택 스택 덤프) + navtest·navhard(최종 평가 때만; GGS 같은 절차로 CPU 생성).
_base_ = ["../v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"]
custom_imports = dict(imports=["tools.c2_navsim_register"], allow_failed_imports=False)
c2_geom = ["results/ggs_20261201/teacher_geom_navtrain.npz",
           "results/c2_final_navsim_20261205/geom/teacher_geom_navtest.npz",
           "results/c2_final_navsim_20261205/geom/teacher_geom_navhard.npz"]
c2_calib = "results/ggs_20261201/calib_teacher_geom.json"
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPENavsim",
    det_denoising=dict(enabled=False),
    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom=c2_geom, calib=c2_calib),
    c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03),
    c2rp=dict(w_mfe=1.0, lam_occ=1.0, ego_status_dim=4),
    c2rp_navsim=dict(t_fut=8, norm_offset=(32.0, -1.0), norm_scale=(34.0, 24.0)),
    plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3))))
