# 신규(2026-11-30, 추가 군 mf_gmn — docs/meanflow_planner_20261130.md §8): ft_mf_base.py 와 같고 사전만 MeanFuser(arXiv 2602.20060)식
#   자료 적합 Gaussian 혼합(성분 평균 = 앵커, 앵커·시점·축별 σ = navtrain 정답 잔차 표준편차, 관문 token 제외 적합).
#   σ 표: results/meanflow_20261130/gmn_sigma.npz(tools/navsim/meanflow/fit_gmn_sigma.py; 4 s 중앙 전진 1.82 m·횡 1.68 m — splat 사전 5.8/4.1 m 의 약 1/3,
#   splat 사전은 0.5 s 경유점에도 같은 크기의 잡음을 준다).
_base_ = ["./ft_mf_base.py"]
model = dict(head=dict(onedecoder_head=dict(plan_meanflow=dict(prior_mode="gmn",
                                                              gmn_sigma_path="results/meanflow_20261130/gmn_sigma.npz"))))
