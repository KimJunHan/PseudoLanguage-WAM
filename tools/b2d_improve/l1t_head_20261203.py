# 수정(2026-12-03): 새 파일 — L1-T 교사 의도 머리(docs/b2d_improve_prereg_20261203.md §3.3). 기여 후보(교사 경로 + 섞기·끔 대조).
"""입력은 B2D 재선택 머리(tools/b2d_teacher_rerank, nuScenes 통과본 head.py)와 같은 자료를 그대로 쓴다:
  X0 33 열(48 모드), 계획 질의 feat16 (48, 256), 교사 토큰 601 × 256(PCA, 같은 out-of-fold 교사), 표본 = 2 Hz 키프레임.
  군: G(교사) / S(경로 clip 단위 순열, 시드 0) / O(교사 경로 없음). 교사 교차 주의는 tanh 게이트 0 초기화.
라벨(결과 전 고정, 지도 없이 경로 기준):
  u = target_point 방향(|target| > 5 m, 앞쪽과 이루는 각 ≤ 20° 일 때만), e = GT 3 s 끝점(|e| ≥ 3 m), 명령 ∈ {STRAIGHT, LANEFOLLOW}.
  o = u × e(경로 방향 기준 횡 변위, +x 쪽 양수). |o| ≥ 1.5 m → 옆 이동(o<0 → 1, o>0 → 2), |o| < 0.5 m → 0, 그 밖 무시.
학습(고정, 고르지 않음): AdamW lr 1e-3, wd 0.01, 6 epoch, batch 256, warmup 200, 교차 엔트로피(클래스 빈도 역수 가중), 머리 시드 0/1/2.
X0 표준화 = train 라벨 표본 통계. 출력: results/b2d_improve_20261203/l1t/{head_s{s}_{arm}.pth, stats_s{s}_{arm}.npz, val_s{s}_{arm}.npz}.
판정(val 1 회, judge): 옆 이동(1∪2) 대 0 AUROC. 교사 귀속 = 평균 Δ(G−S) ≥ +0.005 · 세 시드 > 0, 평균 Δ(G−O) ≥ +0.005 · 세 시드 > 0,
  clip 부트스트랩(2,000 회) G−O 차의 2.5 백분위 > 0. 폐쇄 루프 L1-T 갈래 = G 시드 0, 교사 끔 갈래 = O 시드 0(판정과 무관하게 사전 등록대로 돈다).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
os.environ.setdefault("RERANK_W", os.path.join(ROOT, "results/b2d_teacher_rerank_20261202"))
sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_teacher_rerank"))
import head as NH  # noqa: E402

OUT = os.path.join(ROOT, "results/b2d_improve_20261203/l1t")
ACT = os.path.join(ROOT, "results/b2d_action_head_20261202/act_s0_{}.npz")
LR, EPOCHS, BATCH, WARM = 1e-3, 6, 256, 200


def labels(split, z):
    a = np.load(ACT.format(split), allow_pickle=True)
    assert (a["tokens"] == z["tokens"]).all(), "act·prep 표본 순서 불일치"
    t = a["target"].astype(np.float64); e = a["gt"][:, 5].astype(np.float64)
    nt = np.linalg.norm(t, axis=1); ang = np.degrees(np.arctan2(t[:, 0], t[:, 1]))
    u = t / np.maximum(nt[:, None], 1e-6)
    o = u[:, 1] * e[:, 0] - u[:, 0] * e[:, 1]
    ok = z["ev"] & (nt > 5) & (np.abs(ang) <= 20) & np.isin(a["cmd"], [2, 3]) & (np.linalg.norm(e, axis=1) >= 3)
    y = np.full(len(z["ev"]), -1, np.int64)
    y[ok & (np.abs(o) < 0.5)] = 0
    y[ok & (o <= -1.5)] = 1
    y[ok & (o >= 1.5)] = 2
    return y


def build(arm, d0, seg):
    import torch
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.qn = nn.LayerNorm(256)
            self.inp = nn.Sequential(nn.Linear(d0 + 256, 256), nn.GELU(), nn.Linear(256, 256))
            self.sa = nn.TransformerEncoderLayer(256, 8, 1024, dropout=0.1, batch_first=True, norm_first=True)
            self.use_t = arm != "O"
            if self.use_t:
                self.tn = nn.LayerNorm(256); self.tp = nn.Linear(256, 256)
                self.temb = nn.Parameter(torch.zeros(len(seg) - 1, 256))
                tid = torch.zeros(int(seg[-1]), dtype=torch.long)
                for k in range(len(seg) - 1):
                    tid[seg[k]:seg[k + 1]] = k
                self.register_buffer("tid", tid)
                self.xn = nn.LayerNorm(256); self.xa = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
                self.gate = nn.Parameter(torch.zeros(1))
            self.fn = nn.LayerNorm(256); self.ff = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 256))
            self.on = nn.LayerNorm(256); self.out = nn.Linear(256, 3)

        def forward(self, x0, q, t=None):
            h = self.sa(self.inp(torch.cat([x0, self.qn(q)], -1)))
            if self.use_t:
                kv = self.tp(self.tn(t)) + self.temb[self.tid]
                a, _ = self.xa(self.xn(h), kv, kv, need_weights=False)
                h = h + torch.tanh(self.gate) * a
            h = h + self.ff(self.fn(h))
            return self.out(self.on(h).mean(1))
    return Head()


def auroc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    p = y == 1; n1, n0 = p.sum(), (~p).sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def cmd_train(seed, arm, T):
    import torch
    import torch.nn.functional as F
    os.makedirs(OUT, exist_ok=True)
    seg = np.load(os.path.join(NH.W, "teacher", "meta.npz"))["seg"]
    zt = NH.load(0, "train"); zv = NH.load(0, "val")
    yt = labels("train", zt); yv = labels("val", zv)
    tri = np.where(yt >= 0)[0]; vai = np.where(yv >= 0)[0]
    x0t = zt["X0"].astype(np.float32)
    st = (x0t[tri].reshape(-1, 33).mean(0), x0t[tri].reshape(-1, 33).std(0) + 1e-6)
    dev = "cuda"

    def prep(z, rows_arm):
        x0 = torch.as_tensor((z["X0"].astype(np.float32) - st[0]) / st[1], device=dev)
        q = torch.as_tensor(z["feat16"].astype(np.float32), device=dev)
        tr = torch.as_tensor(NH.teacher_rows(z, rows_arm), device=dev)
        return x0, q, tr
    Xt, Qt, TRt = prep(zt, arm); Xv, Qv, TRv = prep(zv, arm)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = build(arm, 33, seg).to(dev)
    cnt = np.bincount(yt[tri], minlength=3).astype(np.float64)
    w = torch.as_tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    ytt = torch.as_tensor(yt, device=dev); step = 0
    for ep in range(1, EPOCHS + 1):
        m.train(); perm = rng.permutation(tri); tot = 0.0; nb = 0
        for b in range(0, len(perm), BATCH):
            ix = torch.as_tensor(perm[b:b + BATCH], device=dev)
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, (step + 1) / WARM)
            t = T[TRt[ix]].float() if arm != "O" else None
            loss = F.cross_entropy(m(Xt[ix], Qt[ix], t), ytt[ix], weight=w)
            if not torch.isfinite(loss):
                raise RuntimeError(f"비유한 손실 ep {ep}")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; tot += float(loss); nb += 1
        g = float(torch.tanh(m.gate)) if m.use_t else None
        print(f"[{arm} s{seed}] ep {ep} loss {tot / nb:.4f} gate {g}", flush=True)
    m.eval(); P = []
    with torch.no_grad():
        for b in range(0, len(vai), 512):
            ix = torch.as_tensor(vai[b:b + 512], device=dev)
            t = T[TRv[ix]].float() if arm != "O" else None
            P.append(torch.softmax(m(Xv[ix], Qv[ix], t), -1).cpu().numpy())
    P = np.concatenate(P)
    pth = os.path.join(OUT, f"head_s{seed}_{arm}.pth")
    torch.save(m.state_dict(), pth)
    np.savez(os.path.join(OUT, f"stats_s{seed}_{arm}.npz"), mu=st[0], sd=st[1])
    np.savez(os.path.join(OUT, f"val_s{seed}_{arm}.npz"), P=P, y=yv[vai], idx=vai, scene=zv["scene"][vai],
             md5=hashlib.md5(open(pth, "rb").read()).hexdigest(), gate=np.float64(g if g is not None else np.nan))
    print(f"[{arm} s{seed}] 저장(val 예측 기록만, 지표는 judge 에서)", flush=True)


def cmd_judge():
    if os.path.exists(os.path.join(OUT, "judge.json")):
        raise SystemExit("judge.json 이 이미 있다 — 1 회만")
    res = {"auroc": {}}
    for s in (0, 1, 2):
        for a in "GSO":
            z = np.load(os.path.join(OUT, f"val_s{s}_{a}.npz"), allow_pickle=True)
            yb = (z["y"] > 0).astype(int); sc = z["P"][:, 1] + z["P"][:, 2]
            res["auroc"][f"s{s}_{a}"] = auroc(sc, yb)
            if s == 0 and a == "G":
                res["n_val"] = int(len(yb)); res["n_pos"] = int(yb.sum())
    d_gs = [res["auroc"][f"s{s}_G"] - res["auroc"][f"s{s}_S"] for s in range(3)]
    d_go = [res["auroc"][f"s{s}_G"] - res["auroc"][f"s{s}_O"] for s in range(3)]
    # clip 부트스트랩: 세 시드 평균 점수
    Z = {a: [np.load(os.path.join(OUT, f"val_s{s}_{a}.npz"), allow_pickle=True) for s in range(3)] for a in "GO"}
    y = (Z["G"][0]["y"] > 0).astype(int); sc = Z["G"][0]["scene"]
    mg = np.mean([z["P"][:, 1] + z["P"][:, 2] for z in Z["G"]], 0); mo = np.mean([z["P"][:, 1] + z["P"][:, 2] for z in Z["O"]], 0)
    clips = np.unique(sc); byc = {c: np.where(sc == c)[0] for c in clips}; rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        ii = np.concatenate([byc[c] for c in rng.choice(clips, len(clips))])
        if y[ii].min() == y[ii].max():
            continue
        bs.append(auroc(mg[ii], y[ii]) - auroc(mo[ii], y[ii]))
    res.update(d_GS=d_gs, d_GO=d_go, boot_GO_p2_5=float(np.percentile(bs, 2.5)), n_boot=len(bs))
    res["teacher_attribution_pass"] = bool(np.mean(d_gs) >= 0.005 and min(d_gs) > 0 and np.mean(d_go) >= 0.005 and min(d_go) > 0
                                           and res["boot_GO_p2_5"] > 0)
    json.dump(res, open(os.path.join(OUT, "judge.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "judge", "labels"])
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--arms", default="G,S,O")
    a = ap.parse_args()
    if a.cmd == "judge":
        cmd_judge()
    elif a.cmd == "labels":
        for sp in ("train", "val"):
            z = NH.load(0, sp); y = labels(sp, z); print(sp, np.bincount(y[y >= 0], minlength=3), (y >= 0).sum())
    else:
        T = NH.load_T()
        for s in [int(x) for x in a.seeds.split(",")]:
            for arm in a.arms.split(","):
                cmd_train(s, arm, T)
