# 신규(2026-11-30): MeanFlow 관문 추가 군 mf_gmn(docs/meanflow_planner_20261130.md §8) — MeanFuser(arXiv 2602.20060, CVPR 2026)의
#   'Gaussian Mixture Noise'(자료 군집의 평균·표준편차로 성분을 정한 사전) 를 우리 앵커에 맞춘 것: 성분 평균 = 모델의 계획 앵커 a_k(48 = 명령 3 × 16,
#   GRPO 체크포인트의 plan_instance_bank.anchor — 시드 3 개 같음), 성분 표준편차 σ_{k,t,축} = 그 앵커에 배정된 navtrain 정답의 정규화 잔차 표준편차.
#   배정 = 학습 짝과 같은 규칙(정답 명령 그룹 안에서 경유점 평균 L2 최근접 앵커; get_clean_anchor_plan_target).
#   고정 규칙(결과 보기 전): navtrain 창(dump_eval_modes.all_windows 와 같은 4 프레임 조건)의 현재 프레임 중 미래 마스크 8 개 모두 유효한 것,
#     관문 평가 token(chains_ext 45,210 = tune + held)은 빼고 적합. 표본 < 50 인 앵커는 같은 명령 그룹 합동 표준편차, σ 하한 0.003(정규화, ≈ 0.1 m).
#   정규화 = 기존 확산과 같은 (x − (32, −1)) / (34, 24). 출력 npz: sigma (48, 8, 2) float32(앵커 순서 = [명령][모드]), mean_resid, count, 메타.
#   사용: PYTHONPATH=. python tools/navsim/meanflow/fit_gmn_sigma.py --out results/meanflow_20261130/gmn_sigma.npz
import argparse
import json
import pickle

import numpy as np
import torch

OFF, SC = np.array([32.0, -1.0]), np.array([34.0, 24.0])
NAV2CMD3 = {0: 0, 1: 1, 2: 2, 3: 1}
WIN = 4


def all_windows(infos):  # tools/navsim/headroom/dump_eval_modes.all_windows 와 같은 조건(그 모듈은 import 부수 효과가 있어 사본)
    out = []
    for i, x in enumerate(infos):
        if not x.get("is_eval_frame") or i < WIN - 1:
            continue
        w = list(range(i - WIN + 1, i + 1))
        if any(infos[j]["scene_token"] != x["scene_token"] for j in w):
            continue
        fi = [infos[j]["frame_index_in_log"] for j in w]
        ts = np.diff([infos[j]["timestamp"] for j in w]) / 1e6
        if any(b - a != 1 for a, b in zip(fi, fi[1:])) or not np.all((ts > 0.4) & (ts < 0.6)):
            continue
        out.append(w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="data/infos/navsim_20261019/navsim_navtrain.pkl")
    ap.add_argument("--ckpt", default="results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth")
    ap.add_argument("--exclude", default="results/navsim_epdms90_20261123/chains_ext.npz")
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--floor", type=float, default=0.003)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    st = st.get("state_dict", st)
    anc = st["head.onedecoder_head.plan_instance_bank.anchor"].double().numpy().reshape(3, 16, 8, 2)
    anc_n = (anc - OFF) / SC
    infos = pickle.load(open(a.pkl, "rb"))["infos"]
    excl = set(str(t) for t in np.load(a.exclude)["tokens"])
    wins = all_windows(infos)
    X, C, n_ex, n_mask = [], [], 0, 0
    for w in wins:
        x = infos[w[-1]]
        if x["navsim_token"] in excl:
            n_ex += 1
            continue
        m = np.asarray(x["gt_ego_fut_masks"])
        if not (m > 0).all():
            n_mask += 1
            continue
        X.append(np.cumsum(np.asarray(x["gt_ego_fut_trajs"], np.float64), 0))
        C.append(NAV2CMD3[int(np.argmax(x["driving_command"]))])
    X, C = np.stack(X), np.array(C)
    if not np.isfinite(X).all():
        raise RuntimeError("비유한 정답")
    Xn = (X - OFF) / SC
    d = np.linalg.norm(anc[C] - X[:, None], axis=-1).mean(-1)      # (n, 16) m 거리(학습 짝과 같은 규칙)
    k = d.argmin(1)
    sig = np.zeros((3, 16, 8, 2)); mu = np.zeros_like(sig); cnt = np.zeros((3, 16), int); pooled = np.zeros((3, 8, 2))
    for c in range(3):
        rc = Xn[C == c] - anc_n[c][k[C == c]]
        pooled[c] = rc.std(0)
        for j in range(16):
            r = Xn[(C == c) & (k == j)] - anc_n[c, j]
            cnt[c, j] = len(r)
            if len(r) >= a.min_count:
                sig[c, j], mu[c, j] = r.std(0), r.mean(0)
            else:
                sig[c, j], mu[c, j] = pooled[c], (r.mean(0) if len(r) else 0.0)
    sig = np.maximum(sig, a.floor)
    np.savez(a.out, sigma=sig.reshape(48, 8, 2).astype(np.float32), mean_resid=mu.reshape(48, 8, 2).astype(np.float32),
             count=cnt.reshape(48), pooled=pooled.astype(np.float32))
    meta = dict(n_fit=int(len(X)), n_windows=len(wins), n_excluded_gate_tokens=n_ex, n_partial_mask=n_mask, min_count=a.min_count,
                floor=a.floor, ckpt=a.ckpt, pkl=a.pkl, fallback_anchors=int((cnt < a.min_count).sum()),
                sigma_m_end_median=dict(forward=float(np.median(sig[..., -1, 0]) * SC[0]), lateral=float(np.median(sig[..., -1, 1]) * SC[1])),
                sigma_m_end_range=dict(forward=[float(sig[..., -1, 0].min() * SC[0]), float(sig[..., -1, 0].max() * SC[0])],
                                       lateral=[float(sig[..., -1, 1].min() * SC[1]), float(sig[..., -1, 1].max() * SC[1])]),
                mean_resid_end_abs_median_m=float(np.median(np.abs(mu[..., -1, :]) * SC)),
                counts_per_cmd=cnt.sum(1).tolist())
    json.dump(meta, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
