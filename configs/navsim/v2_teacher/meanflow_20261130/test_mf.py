# 신규(2026-11-30): MeanFlow 관문 — MeanFlow 군 체크포인트의 결정적 평가·덤프 config.
#   = 현재 최종 평가 config(../stage2/test_e3_nuim_gtfilt_vz0_b32.py) + 디코더 SparseOneDecoderMeanFlow + 같은 plan_meanflow(학습 config 와 같은 값).
#   대조군 덤프는 원래 평가 config 를 그대로 쓴다.
_base_ = ["../stage2/test_e3_nuim_gtfilt_vz0_b32.py"]
custom_imports = dict(imports=["tools.navsim_v2_teacher_register", "tools.plan_diffusion_map_register", "tools.plan_meanflow_register"],
                      allow_failed_imports=False)
plan_meanflow = dict(type="PlanMeanFlowHead", embed_dims=256, ego_fut_ts=8, hidden_dims=256, num_blocks=3, time_scale=1.0,
                     prior_t=None, n_draws=4, t_mu=-0.4, t_sigma=1.0, ratio_r_neq_t=0.25, adaptive_p=1.0, adaptive_c=1e-3,
                     loss_weight=1.0, infer_steps=1, prior_seed=1000, replace_output=True, cond_on_pred=True)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderMeanFlow", plan_meanflow=plan_meanflow)))
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_meanflow_20261130_test_mf")
