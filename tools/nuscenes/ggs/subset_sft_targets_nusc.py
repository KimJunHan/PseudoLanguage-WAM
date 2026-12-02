# 신규(2026-12-01): GGS-N 학습 겹 A 용 MCMC SFT 정답 부분집합 — 데이터셋(models/loader/nuscenes/dataset.py _load_plan_sft)이 정답 npz token 집합 = ann_file token 집합을
#   엄격 요구하므로(대체·건너뛰기 없음), 이전 언어 최종 SFT 정답(results/mcmc_sft/nuim_e3_ema_v23/targets_mcmc.npz, 읽기만)에서 겹 A token 행만 그대로 골라 새 npz 로 쓴다.
#   값은 바꾸지 않는다(행 선택만, 모든 키 같은 순서). 겹 A token 이 원본에 없으면 예외.
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/subset_sft_targets_nusc.py
import pickle  # 프로젝트 자체 info pkl(신뢰 자료)
import numpy as np

SRC = "results/mcmc_sft/nuim_e3_ema_v23/targets_mcmc.npz"
ANN = "results/ggs_nusc_20261201/infos/nuscenes_infos_ggsA_train.pkl"
OUT = "results/ggs_nusc_20261201/targets_mcmc_ggsA.npz"
z = np.load(SRC, allow_pickle=False)
want = [i["token"] for i in pickle.load(open(ANN, "rb"))["infos"]]
pos = {str(t): k for k, t in enumerate(z["token"])}
miss = [t for t in want if t not in pos]
if miss:
    raise SystemExit(f"원본 정답에 없는 겹 A token {len(miss)}")
sel = np.array([pos[t] for t in want])
out = {k: (z[k][sel] if z[k].ndim and z[k].shape[0] == len(z["token"]) else z[k]) for k in z.files}
assert not bool(out["smoke"])
np.savez(OUT, **out)
print("ok", OUT, len(sel), {k: v.shape for k, v in out.items()})
