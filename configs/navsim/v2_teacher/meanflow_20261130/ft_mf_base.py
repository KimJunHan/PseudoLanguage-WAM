# 신규(2026-11-30): MeanFlow 군 — ft_base.py 와 같고 디코더만 SparseOneDecoderMeanFlow + plan_meanflow 머리(models/decoder/noise_t/plan_meanflow.py).
#   머리 lr = 2e-6 × 100 = 2e-4(새로 초기화되는 작은 머리; 기존 계획 모듈 lr 배수 10 과 별도). 나머지 lr 배수·동결·길이는 대조군과 같다.
_base_ = ["./ft_base.py"]
plan_meanflow = dict(type="PlanMeanFlowHead", embed_dims=256, ego_fut_ts=8, hidden_dims=256, num_blocks=3, time_scale=1.0,
                     prior_t=None,            # None = plan_diffusion.trunc_steps − 1 = 49 (지도 정렬 잡음 1σ 전진 5.8 m·횡 4.1 m)
                     n_draws=4, t_mu=-0.4, t_sigma=1.0, ratio_r_neq_t=0.25, adaptive_p=1.0, adaptive_c=1e-3,  # 논문 기본값
                     loss_weight=1.0, infer_steps=1, prior_seed=1000, replace_output=True, cond_on_pred=True)
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderMeanFlow", plan_meanflow=plan_meanflow)))
optimizer = dict(paramwise_cfg=dict(custom_keys={"plan_meanflow": dict(lr_mult=100.0)}))
