# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 — 구성 요소 학습(안전 헤드·EC 벌점·판정기). 레시피는 NAVSIM 원본과 같다.
"""안전 헤드 = tools/navsim/safety_scorer/train_heads.py 레시피(SafetyHeads MLP, 20 에폭, AdamW 1e-3·wd 1e-4, 배치 4096, cosine,
  보정 분할 sha256(token)%10==0, 헤드별 온도 격자 0.25–8 NLL 최소). 헤드 수 H·궤적 차원은 데이터셋 라벨·후보 길이에 따름.
EC 벌점 = tools/navsim/ec_consistency/ec_select.py 레시피(GBDT 분류 300·lr 0.05·잎 31, 행 = 직전 기준 선택 + 무작위 다른 후보 1 개).
판정기 = core.fit_bag(NAVSIM tune_ag 설정).
"""
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "safety_scorer"))
import common as C  # noqa: E402  (SafetyHeads: 후보별 독립 MLP — 데이터셋 무관 구조)

from . import geom as G  # noqa: E402

T_GRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 121))


def _nll(z, y):
    z = np.asarray(z, np.float64)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def calib_mask(tokens):
    return np.array([int.from_bytes(hashlib.sha256(str(t).encode()).digest()[:8], "little") % 10 == 0 for t in tokens])


def _inputs(D, rows):
    import torch
    K = D["feat"].shape[1]
    q = torch.from_numpy(D["feat"][rows].reshape(-1, D["feat"].shape[-1]).astype(np.float32))
    t = torch.from_numpy(D["traj"][rows].reshape(len(rows) * K, -1).astype(np.float32))
    v = torch.from_numpy(D["veto"][rows].reshape(-1).astype(np.float32))
    return q, t, v


def fit_safety(D, rows, seed=0, epochs=20, batch=4096, lr=1e-3, wd=1e-4, threads=8):
    import torch
    import torch.nn.functional as Fn
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    rows = np.asarray(rows)
    cm = calib_mask(D["tokens"][rows])
    tr, ca = rows[~cm], rows[cm]
    H = D["fail"].shape[-1]
    Q, TT, V = _inputs(D, tr)
    Y = torch.from_numpy(D["fail"][tr].reshape(-1, H).astype(np.float32))
    model = C.SafetyHeads(dt=TT.shape[1], n_heads=H)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = len(Q); steps = epochs * ((n + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            loss = Fn.binary_cross_entropy_with_logits(model(Q[b], TT[b], V[b]), Y[b])
            if not torch.isfinite(loss):
                raise RuntimeError("안전 헤드 비유한 손실")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    zc = _logits(model, D, ca)
    yc = D["fail"][ca]
    temps = []
    for h in range(H):
        losses = [_nll(zc[..., h].ravel() / T, yc[..., h].ravel()) for T in T_GRID]
        temps.append(float(T_GRID[int(np.argmin(losses))]))
    return dict(model=model, temps=np.array(temps))


def _logits(model, D, rows, chunk=8192):
    import torch
    K = D["feat"].shape[1]
    q, t, v = _inputs(D, rows)
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(q), chunk):
            out.append(model(q[i:i + chunk], t[i:i + chunk], v[i:i + chunk]))
    return torch.cat(out).numpy().reshape(len(rows), K, -1)


def safety_p(sh, D, rows=None):
    rows = np.arange(len(D["tokens"])) if rows is None else rows
    z = _logits(sh["model"], D, rows)
    return 1 / (1 + np.exp(-z / sh["temps"]))


def fit_ec_pen(D, F, base, rows, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in rows:
        p = D["prev"][i]
        if p < 0:
            continue
        js = [base[p]]
        others = [j for j in np.where(~D["veto"][p])[0] if j != base[p]]
        if others:
            js.append(int(rng.choice(others)))
        for j in js:
            X.append(F[i, j]); y.append(1.0 - D["EC"][i, :, j])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    return m.fit(np.concatenate(X), np.concatenate(y).astype(int))
