# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 3 단계 — 장면 조건 후보 채점기 nn3(Hydra-MDP/GTRS 식, 기존 덤프 특징만). 기존 소스 무수정.
"""docs/navsim_epdms92_stage3_20261130.md §0.2 의 고정 구성.
입력: stage2_lib.load("cur", seed, "tune") 의 d(feat·poses·raw·veto·L·mf·ego·cmd·prev·sub) + mapdump modes.npz 의 예측 지도 폴리라인.
출력 열 OUT = (nc, dac, ddc, tlc, ttc 실패 logit, ep 회귀 logit). 파이프라인 열 p' = (nc, dac, ttc, ddc) 확률.
교차 적합 nn_table: stage2_lib.mheads_table 과 같은 꼴(학습 겹 행 = 안쪽 2 겹 바깥 예측, 시험 겹 행 = 학습 겹 전체 학습 망).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OUT = ("nc", "dac", "ddc", "tlc", "ttc", "ep")
SUBCOL = {"nc": 0, "dac": 1, "ddc": 2, "tlc": 3, "ep": 4, "ttc": 5}
MF_SCALE = np.array([30, 30, 1, 30, 30, 1.5708, 1.5708, 30, 10, 10, 30], np.float32)
MAP_THR = 0.3
HP = dict(d=128, heads=4, layers=2, ffn=256, lr=1e-3, wd=1e-4, epochs=12, batch=128, seed=0)


def load_map_raw(seed, tokens):
    """mapdump s{seed}_{a,b}/modes.npz → token 순서대로 (n,64,40) ego 좌표 /30, (n,64) 점수, (n,64) 클래스."""
    W92 = "results/navsim_epdms92_20261127"
    tk, mp, ms, ml, l2 = [], [], [], [], []
    for n in ("a", "b"):
        z = np.load(os.path.join(W92, "mapdump", f"s{seed}_{n}", "modes.npz"))
        tk.append(z["tokens"].astype(str)); mp.append(z["map_pts"]); ms.append(z["map_scores"]); ml.append(z["map_labels"]); l2.append(z["lidar2ego"])
    tk = np.concatenate(tk); ix = {t: i for i, t in enumerate(tk)}
    j = np.array([ix[t] for t in tokens])
    mp = np.concatenate(mp)[j].astype(np.float32); ms = np.concatenate(ms)[j]; ml = np.concatenate(ml)[j]; l2 = np.concatenate(l2)[j]
    R, t = l2[:, :2, :2].astype(np.float32), l2[:, :2, 3].astype(np.float32)
    pts = np.einsum("bij,bepj->bepi", R, mp) + t[:, None, None]
    return (pts / 30.0).reshape(len(j), 64, 40).astype(np.float32), ms.astype(np.float32), ml.astype(np.int64)


def build_inputs(d, mapraw):
    """→ dict of float32 arrays (n,...) — 모델 입력. 모두 배포 가능(모델 출력·자차 입력)."""
    n = len(d["tokens"])
    po = d["poses"].astype(np.float32).copy()
    po[..., 0] /= 30.0; po[..., 1] /= 10.0
    raw = d["raw"]
    rk = np.argsort(np.argsort(raw, 1), 1) / 15.0
    ev = np.hypot(d["ego"][:, 3], d["ego"][:, 4]) / 10.0; ea = np.hypot(d["ego"][:, 5], d["ego"][:, 6]) / 10.0
    cmd = np.eye(3)[d["cmd"]]
    hp = (d["prev"] >= 0).astype(float)
    tok = np.concatenate([ev[:, None], ea[:, None], cmd, hp[:, None]], 1)                    # (n,6)
    sc = np.concatenate([d["veto"][..., None].astype(float), (raw - raw.max(1, keepdims=True))[..., None] / 5.0, rk[..., None],
                         d["L"][..., None] / 40.0, d["mf"] / MF_SCALE, np.repeat(tok[:, None], 16, 1)], -1)   # (n,16,4+11+6)
    mpts, ms, ml = mapraw
    mtok = np.concatenate([mpts, ms[..., None], np.eye(4)[np.clip(ml, -1, 2) + 1][..., 1:]], -1)            # (n,64,44); 클래스 −1 → 0 벡터
    mmask = ms >= MAP_THR
    return dict(feat=d["feat"].astype(np.float32), poses=po.reshape(n, 16, 24), sc=sc.astype(np.float32),
                mtok=mtok.astype(np.float32), mmask=mmask)


def targets(d):
    s = d["sub"]
    y = np.stack([(s[..., SUBCOL[h]] < 1).astype(np.float32) for h in OUT[:5]] + [s[..., SUBCOL["ep"]].astype(np.float32)], -1)
    return y   # (n,16,6)


class Block(nn.Module):
    def __init__(self, d, h, f):
        super().__init__()
        self.n1, self.n2, self.n3, self.nm = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, h, batch_first=True)
        self.ca = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, f), nn.ReLU(), nn.Linear(f, d))

    def forward(self, x, m, mpad):
        y = self.n1(x); x = x + self.sa(y, y, y, need_weights=False)[0]
        y = self.n2(x); mm = self.nm(m); x = x + self.ca(y, mm, mm, key_padding_mask=mpad, need_weights=False)[0]
        return x + self.ff(self.n3(x))


class Scorer3(nn.Module):
    def __init__(self, dsc, d=128, heads=4, layers=2, ffn=256):
        super().__init__()
        self.qn = nn.LayerNorm(256); self.q = nn.Linear(256, d)
        self.tr = nn.Sequential(nn.Linear(24, 128), nn.ReLU(), nn.Linear(128, d))
        self.sc = nn.Sequential(nn.Linear(dsc, 64), nn.ReLU(), nn.Linear(64, d))
        self.mp = nn.Sequential(nn.Linear(44, 128), nn.ReLU(), nn.Linear(128, d))
        self.empty = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList([Block(d, heads, ffn) for _ in range(layers)])
        self.on = nn.LayerNorm(d); self.out = nn.Linear(d, len(OUT))

    def forward(self, feat, poses, sc, mtok, mmask):
        x = self.q(self.qn(feat)) + self.tr(poses) + self.sc(sc)
        m = self.mp(mtok)
        B = m.shape[0]
        m = torch.cat([self.empty.expand(B, 1, -1), m], 1)                     # 빈 지도에도 키 1 개(어텐션 NaN 방지 — 가림만 있는 행 없음)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool), ~mmask], 1)
        for b in self.blocks:
            x = b(x, m, pad)
        return self.out(self.on(x))                                            # (B,16,6)


def _t(X, idx):
    return [torch.from_numpy(X[k][idx]) for k in ("feat", "poses", "sc", "mtok", "mmask")]


def fit(X, Y, rows, seed=HP["seed"], log=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = Scorer3(X["sc"].shape[-1], HP["d"], HP["heads"], HP["layers"], HP["ffn"])
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    nb = (len(rows) + HP["batch"] - 1) // HP["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, HP["epochs"] * nb)
    Yt = torch.from_numpy(Y)
    for ep in range(HP["epochs"]):
        model.train()
        perm = rows[torch.randperm(len(rows), generator=g).numpy()]
        tot = 0.0
        for i in range(nb):
            b = np.sort(perm[i * HP["batch"]:(i + 1) * HP["batch"]])
            z = model(*_t(X, b))
            y = Yt[b]
            loss = Fn.binary_cross_entropy_with_logits(z[..., :5], y[..., :5]) * 5 + Fn.mse_loss(torch.sigmoid(z[..., 5]), y[..., 5]) * 10
            if not torch.isfinite(loss):
                raise RuntimeError(f"손실 비유한 (에폭 {ep}, 묶음 {i}) — 원인 조사 필요")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(b)
        if log is not None:
            log(f"  에폭 {ep + 1}/{HP['epochs']} 손실 {tot / len(rows):.5f}")
    return model


def predict(model, X, rows, batch=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            out.append(torch.sigmoid(model(*_t(X, rows[i:i + batch]))).numpy())
    return np.concatenate(out).astype(np.float64)                             # (len,16,6) 확률(EP 는 예측 EP)


def pcols(P6):
    """(…,6) → 파이프라인 p' (nc, dac, ttc, ddc)."""
    return P6[..., [0, 1, 4, 2]]


def nn_table(X, Y, train_rows, test_rows, log_names, salt="inner:", log=None):
    """stage2_lib.mheads_table 과 같은 교차 적합 → (n,16,6), 학습 겹 행은 안쪽 바깥 예측, 시험 겹 행은 학습 겹 전체 학습 망 예측."""
    from switch_lib import fold_of
    out = np.full((len(Y), 16, len(OUT)), np.nan)
    inner = np.array([fold_of(lg, 2, salt) for lg in log_names[train_rows]])
    for j in range(2):
        m = fit(X, Y, train_rows[inner != j], log=log)
        out[train_rows[inner == j]] = predict(m, X, train_rows[inner == j])
    m = fit(X, Y, train_rows, log=log)
    if len(test_rows):
        out[test_rows] = predict(m, X, test_rows)
    return out


def pair_auc(y, s, valid):
    """token 안 쌍 AUROC: y (n,16) 실패, s (n,16) 위험, valid (n,16) 비거부. → (값, 쌍 수, 섞인 token 수)."""
    num, den, nt = 0.0, 0.0, 0
    for i in range(len(y)):
        v = valid[i]
        yy, ss = y[i][v].astype(bool), s[i][v]
        a, b = ss[yy], ss[~yy]
        if len(a) == 0 or len(b) == 0:
            continue
        nt += 1
        c = (a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()
        num += c; den += len(a) * len(b)
    return (num / den if den else float("nan")), int(den), nt
