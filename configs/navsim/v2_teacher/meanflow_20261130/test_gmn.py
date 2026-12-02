# 신규(2026-11-30, 추가 군 mf_gmn — §8): test_mf.py 와 같고 사전만 자료 적합 Gaussian 혼합.
_base_ = ["./test_mf.py"]
model = dict(head=dict(onedecoder_head=dict(plan_meanflow=dict(prior_mode="gmn",
                                                              gmn_sigma_path="results/meanflow_20261130/gmn_sigma.npz"))))
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_meanflow_20261130_test_gmn")
