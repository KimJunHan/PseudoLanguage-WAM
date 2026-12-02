# 수정(2026-11-17): 안전 판정 채점기(option B 수정안) 공통부 — 신규 파일(기존 소스 무수정).
"""dump_eval_features.py 의 modes.npz + score_modes.py 의 score/scores.npz 를 token 으로 맞춰 읽고, 모드별 입력·라벨·헤드 모델을 정의한다.
라벨(실패 = 1): NC 실패 = no_at_fault_collisions < 1(0.5 비에이전트 충돌 포함), DAC 실패 = drivable_area_compliance < 1,
  TTC 실패 = time_to_collision_within_bound < 1. 하위 점수 순서는 grpo_scorer.SUBSCORES [nc, dac, ddc, tlc, ep, ttc, lk, hc].
입력(모드마다): feat16(plan_cls_branch 마지막 호출 입력 256-d) · 궤적(라이다 프레임 8×2, 확산 정규화 (x−off)/scale) · −999 거부 표시."""
import os

import numpy as np
import torch
import torch.nn as nn

HEADS = ("nc", "dac", "ttc")
HEAD_COL = {"nc": 0, "dac": 1, "ddc": 2, "tlc": 3, "ep": 4, "ttc": 5, "lk": 6, "hc": 7}
NORM_SCALE = np.array([34.0, 24.0], np.float32)   # configs/navsim/v2_teacher/stage2/train.py plan_diffusion norm_scale
NORM_OFFSET = np.array([32.0, -1.0], np.float32)  # 같은 곳 norm_offset


def load_dir(d):
    """→ dict: tokens (n,), feat (n,16,256) f16, traj (n,16,16) f32, veto (n,16) bool, resc (n,16), raw (n,16), sel (n,),
    sub (n,16,8), epdms (n,16). modes.npz 와 scores.npz 의 token·sel·logit 이 일치하는지 단언."""
    m = np.load(os.path.join(d, "modes.npz"))
    s = np.load(os.path.join(d, "score", "scores.npz"))
    tm, ts = m["tokens"].astype(str), s["tokens"].astype(str)
    if len(tm) != len(ts) or not np.array_equal(tm, ts):
        raise RuntimeError(f"{d}: modes.npz 와 scores.npz 의 token 순서가 다르다")
    if not (np.array_equal(m["sel"], s["sel"]) and np.array_equal(m["resc16"], s["resc16"])):
        raise RuntimeError(f"{d}: sel/resc16 불일치")
    names = list(s["subscore_names"].astype(str))
    if names[0] != "no_at_fault_collisions" or names[1] != "drivable_area_compliance" or names[5] != "time_to_collision_within_bound":
        raise RuntimeError(f"하위 점수 순서 가정 위반: {names}")
    traj = (m["modes16"].astype(np.float32) - NORM_OFFSET) / NORM_SCALE
    L = np.linalg.norm(m["modes16"][:, :, -1].astype(np.float64), axis=-1)   # 수정(2026-11-17): heads_v3 — 모드 끝점 거리(m, 진행 대용)
    return dict(tokens=tm, feat=m["feat16"], traj=traj.reshape(len(tm), 16, 16), veto=m["veto16"].astype(bool), L=L,
                resc=m["resc16"].astype(np.float64), raw=m["raw16"].astype(np.float64), sel=m["sel"].astype(int),
                sub=s["subscores"].astype(np.float64), epdms=s["epdms"].astype(np.float64))


def concat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def labels(d, heads=HEADS):
    return np.stack([(d["sub"][..., HEAD_COL[h]] < 1.0) for h in heads], -1).astype(np.float32)   # (n,16,H)


N_EXTRA = 4


def extra_features(d):
    """수정(2026-11-17): heads_v3 (c) — 장면 안 상대 특징 (n,16,4): 원시 logit − 장면 최대, 원시 logit 순위/15, 끝점 거리/40 m, 끝점 거리/장면 최대."""
    raw = d["raw"]
    rk = np.argsort(np.argsort(raw, 1), 1) / 15.0
    L = d["L"]
    return np.stack([raw - raw.max(1, keepdims=True), rk, L / 40.0, L / np.maximum(L.max(1, keepdims=True), 1e-3)], -1).astype(np.float32)


class SafetyHeads(nn.Module):
    """모드별 독립: [LN(q) ; MLP(traj) ; veto (; 장면 상대 특징 n_extra)] → 2 × (Linear-ReLU-LN 256) → H logit(실패).
    n_extra = 0 이면 heads_v1 과 같은 구조(state_dict 호환)."""

    def __init__(self, dq=256, dt=16, hidden=256, n_heads=len(HEADS), n_extra=0):
        super().__init__()
        self.n_extra = n_extra
        self.q_norm = nn.LayerNorm(dq)
        self.traj = nn.Sequential(nn.Linear(dt, 128), nn.ReLU(), nn.Linear(128, hidden))
        self.trunk = nn.Sequential(nn.Linear(dq + hidden + 1 + n_extra, hidden), nn.ReLU(), nn.LayerNorm(hidden),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.LayerNorm(hidden))
        self.out = nn.Linear(hidden, n_heads)

    def forward(self, q, traj, veto, extra=None):
        parts = [self.q_norm(q), self.traj(traj), veto[..., None]]
        if self.n_extra:
            parts.append(extra)
        return self.out(self.trunk(torch.cat(parts, -1)))


def predict_logits(model, d, batch=8192):
    q = torch.from_numpy(d["feat"].reshape(-1, d["feat"].shape[-1]).astype(np.float32))
    t = torch.from_numpy(d["traj"].reshape(-1, 16))
    v = torch.from_numpy(d["veto"].reshape(-1).astype(np.float32))
    x = torch.from_numpy(extra_features(d).reshape(-1, N_EXTRA)) if model.n_extra else None
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(q), batch):
            out.append(model(q[i:i + batch], t[i:i + batch], v[i:i + batch], None if x is None else x[i:i + batch]))
    return torch.cat(out).numpy().reshape(len(d["tokens"]), 16, -1)


def auc(y, s):
    """순위 기반 ROC AUC(동점 평균 순위). 한쪽 클래스가 없으면 NaN."""
    from scipy.stats import rankdata
    y = np.asarray(y).ravel().astype(bool); s = np.asarray(s).ravel()
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load_modes_only(d):
    """수정(2026-11-17): 라벨 없는 분할(navtest·navhard 적용) — dump_eval_split.py 의 modes.npz 만 읽는다(채점 파일 없음).
    load_dir 과 같은 키(라벨 키 sub·epdms 제외) + poses16."""
    m = np.load(os.path.join(d, "modes.npz"))
    tm = m["tokens"].astype(str)
    traj = (m["modes16"].astype(np.float32) - NORM_OFFSET) / NORM_SCALE
    L = np.linalg.norm(m["modes16"][:, :, -1].astype(np.float64), axis=-1)
    return dict(tokens=tm, feat=m["feat16"], traj=traj.reshape(len(tm), 16, 16), veto=m["veto16"].astype(bool), L=L,
                resc=m["resc16"].astype(np.float64), raw=m["raw16"].astype(np.float64), sel=m["sel"].astype(int),
                poses16=m["poses16"])
