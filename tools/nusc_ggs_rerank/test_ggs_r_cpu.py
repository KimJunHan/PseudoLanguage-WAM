# 신규(2026-12-02): GGS-R CPU 단위 시험 — 설계 docs/ggs_r_nusc_20261202.md §5. val 은 섞기 공여 검사(장면 이름만)에만 쓰고 라벨·예측은 읽지 않는다.
#   T1 렌더 정확성(닫힌 꼴 단일 Gaussian·무차별 반복 대조·앞→뒤 순서·자차 상자 칸) T2 섞기 공여 같은 장면 0·고정점 0
#   T3 게이트 0 = 재선택 머리 G 출력(비트 동일, 통과본 가중치 head_s0_G.pth) T4 장 기하 단언(정렬·유효·비유한)
#   T5 train 진단: 교사 장 자차 상자 칸 A 와 후보 충돌 라벨 AUROC(실제 > 섞기) — 판정 아님
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.nusc_ggs_rerank import ggs_field as GF  # noqa: E402
from tools.nusc_ggs_rerank import head_ggs as HG  # noqa: E402
import tools.nusc_teacher_rerank.head as RH  # noqa: E402

torch.set_num_threads(8)
OK = []


def check(name, cond, msg=""):
    OK.append(bool(cond)); print(f"[{'통과' if cond else '실패'}] {name} {msg}", flush=True)


def brute(traj, fld):
    B, M, T, _ = traj.shape
    pts, hd = GF.probe_points(traj.reshape(B * M, T, 2)); pts = pts.reshape(B, M, T, GF.P, 2); hd = hd.reshape(B, M, T, 2)
    Kk = fld["mean0"].shape[1]
    wt = torch.zeros(B, M, T, GF.P, Kk, dtype=torch.float64); A = torch.zeros(B, M, T, GF.P, dtype=torch.float64)
    for b in range(B):
        for m in range(M):
            for t in range(T):
                tau = (t + 1) * GF.DT
                u = hd[b, m, t]; v = torch.stack([-u[1], u[0]])
                ce = GF.EGO_L ** 2 / 12 * torch.outer(u, u) + GF.EGO_W ** 2 / 12 * torch.outer(v, v)
                for p in range(GF.P):
                    tr = 1.0
                    for k in range(Kk):
                        mu = fld["mean0"][b, k] + fld["vel"][b, k] * tau
                        C = fld["cov0"][b, k] + (fld["grow"][b, k] * tau) ** 2 * torch.eye(2, dtype=torch.float64)
                        if p == GF.P - 1:
                            C = C + ce
                        dd = pts[b, m, t, p] - mu
                        w = min(float(fld["op"][b, k] * torch.exp(-0.5 * dd @ torch.linalg.inv(C) @ dd)), 0.99) * float(fld["valid"][b, k])
                        wt[b, m, t, p, k] = w * tr; tr *= (1 - w)
                    A[b, m, t, p] = 1 - tr
    return wt, A


def main():
    g = torch.Generator().manual_seed(0)
    # T1a 무차별 대조
    B, M, T, Kk = 2, 3, 6, 5
    traj = torch.cumsum(torch.randn(B, M, T, 2, generator=g, dtype=torch.float64) + torch.tensor([0.0, 2.0], dtype=torch.float64), 2)
    L = torch.randn(B, Kk, 2, 2, generator=g, dtype=torch.float64)
    fld = dict(mean0=torch.randn(B, Kk, 2, generator=g, dtype=torch.float64) * 5 + torch.tensor([0.0, 6.0], dtype=torch.float64),
               vel=torch.randn(B, Kk, 2, generator=g, dtype=torch.float64), cov0=L @ L.transpose(-1, -2) + 0.5 * torch.eye(2, dtype=torch.float64),
               grow=torch.rand(B, Kk, generator=g, dtype=torch.float64), op=torch.rand(B, Kk, generator=g, dtype=torch.float64),
               valid=torch.tensor([[1, 1, 0, 1, 1], [1, 0, 1, 1, 1]], dtype=torch.bool))
    wt, A = GF.render_weights(traj, fld); wb, Ab = brute(traj, fld)
    check("T1a 렌더 = 무차별 반복(float64)", (wt - wb).abs().max() < 1e-10 and (A - Ab).abs().max() < 1e-10, f"최대 차 {float((wt - wb).abs().max()):.2e}")
    check("T1b A = Σ 합성 가중", (wt.sum(-1) - A).abs().max() < 1e-12)
    # T1c 단일 Gaussian 닫힌 꼴: 정지 경로점 (0, 5), 물체 등방 σ²=1 at (1, 5.5+... ) — 진행 방위 fallback (0,1)
    tr1 = torch.zeros(1, 1, 6, 2, dtype=torch.float64); tr1[..., 1] = 5.0
    f1 = dict(mean0=torch.tensor([[[1.0, 5.5]]], dtype=torch.float64), vel=torch.zeros(1, 1, 2, dtype=torch.float64),
              cov0=torch.eye(2, dtype=torch.float64)[None, None], grow=torch.zeros(1, 1, dtype=torch.float64),
              op=torch.tensor([[0.8]], dtype=torch.float64), valid=torch.ones(1, 1, dtype=torch.bool))
    w1, _ = GF.render_weights(tr1, f1)
    # t ≥ 1: 경로점 차분 0 → hd = (0,1), 중심 (0, 5.5), 탐침 15 = 중심 + f·(0,1) + l·(−1, 0)
    exp_c = 0.8 * np.exp(-0.5 * 1.0)                 # 중심 탐침(f=0, l=0) 인덱스 = 1*5 + 2 = 7, d = (−1, 0)
    check("T1c 단일 Gaussian 닫힌 꼴", abs(float(w1[0, 0, 3, 7, 0]) - exp_c) < 1e-12, f"{float(w1[0, 0, 3, 7, 0]):.6f} vs {exp_c:.6f}")
    # T1d 앞→뒤: 같은 자리 두 Gaussian α 0.5 → 앞 0.5, 뒤 0.25
    f2 = dict(mean0=torch.tensor([[[0.0, 5.5], [0.0, 5.5]]], dtype=torch.float64), vel=torch.zeros(1, 2, 2, dtype=torch.float64),
              cov0=torch.eye(2, dtype=torch.float64).expand(1, 2, 2, 2).clone(), grow=torch.zeros(1, 2, dtype=torch.float64),
              op=torch.tensor([[0.5, 0.5]], dtype=torch.float64), valid=torch.ones(1, 2, dtype=torch.bool))
    w2, A2 = GF.render_weights(tr1, f2)
    check("T1d 앞→뒤 합성(0.5, 0.25, A 0.75)", abs(float(w2[0, 0, 3, 7, 0]) - 0.5) < 1e-12 and abs(float(w2[0, 0, 3, 7, 1]) - 0.25) < 1e-12
          and abs(float(A2[0, 0, 3, 7]) - 0.75) < 1e-12)
    # T1e 자차 상자 칸: 진행 방향 앞 2 m 물체는 수직 2 m 물체보다 겹침이 크다(자차 길이 축)
    f3 = dict(mean0=torch.tensor([[[0.0, 7.5], [2.0, 5.5]]], dtype=torch.float64), vel=torch.zeros(1, 2, 2, dtype=torch.float64),
              cov0=(0.3 * torch.eye(2, dtype=torch.float64)).expand(1, 2, 2, 2).clone(), grow=torch.zeros(1, 2, dtype=torch.float64),
              op=torch.tensor([[0.9, 0.9]], dtype=torch.float64), valid=torch.tensor([[True, False]]))
    f4 = dict(f3); f4["valid"] = torch.tensor([[False, True]])
    a3 = float(GF.render_weights(tr1, f3)[1][0, 0, 3, -1]); a4 = float(GF.render_weights(tr1, f4)[1][0, 0, 3, -1])
    check("T1e 자차 상자 칸 방향성(앞 > 옆)", a3 > a4, f"{a3:.3f} > {a4:.3f}")
    # T1f 속도 전파: 물체 속도 (0, 2) m/s → τ=3 s 에 6 m 앞
    f5 = dict(f1); f5["mean0"] = torch.tensor([[[0.0, -0.5]]], dtype=torch.float64); f5["vel"] = torch.tensor([[[0.0, 2.0]]], dtype=torch.float64)
    tr5 = torch.zeros(1, 1, 6, 2, dtype=torch.float64); tr5[..., 1] = 5.0
    w5, _ = GF.render_weights(tr5, f5)
    check("T1f 속도 전파(τ=3 s 중심 탐침 = α)", abs(float(w5[0, 0, 5, 7, 0]) - 0.8) < 1e-12)

    # T2 섞기 공여
    for sp in ("train", "val"):
        z = np.load(os.path.join(HG.RW, f"prep_s0_{sp}.npz")); d = np.load(os.path.join(HG.FIELD, f"donor_{sp}.npy"))
        sc = z["scene"]
        check(f"T2 섞기 {sp}: 같은 장면 0·고정점 0", (sc[d] != sc).all() and (d != np.arange(len(d))).all(),
              f"n {len(d)}, 서로 다른 공여 {len(np.unique(d))}(장면 길이가 달라 공여 장면 안 위치 mod 길이 — 재선택 S 군 규칙)")
        rp = np.load(os.path.join(HG.RW, f"prep_s0_{sp}.npz"))["trow"]
        sr = RH.shuffle_rows(sc, rp, seed=0)
        check(f"T2b {sp}: 재선택 S 군과 같은 공여(교사 행)", (sr == rp[d]).all())

    # T3 게이트 0 = G (통과본 가중치)
    seg = np.load(os.path.join(HG.RW, "teacher", "meta.npz"))["seg"]
    m = HG.build(seg).double().eval()
    sd = torch.load(os.path.join(HG.RW, "head_s0_G.pth"), map_location="cpu")
    m.base.load_state_dict(sd)
    ref = RH.build_model("G", 33, seg).double().eval(); ref.load_state_dict(sd)
    zt = np.load(os.path.join(HG.RW, "prep_s0_train.npz"))
    ix = np.where(zt["ev"])[0][:64]
    x0 = torch.randn(64, 16, 33, generator=g, dtype=torch.float64); q = torch.as_tensor(zt["feat16"][ix].astype(np.float64))
    mm = np.memmap(os.path.join(HG.RW, "teacher", "tok_pca256.f16"), np.float16, "r", shape=(len(np.load(os.path.join(HG.RW, "teacher", "meta.npz"))["tokens"]), 601, 256))
    Tt = torch.as_tensor(np.asarray(mm[zt["trow"][ix]]).astype(np.float64))
    ft = GF.load_field(os.path.join(HG.FIELD, "teacher_train.npz"))
    fl = {k: torch.as_tensor(ft[k][ix]) for k in ("mean0", "vel", "cov0", "grow", "op", "valid", "kind", "geom", "slot")}
    fl = {k: (v.double() if v.dtype == torch.float32 else v) for k, v in fl.items()}
    traj = torch.as_tensor(zt["reg"][ix].astype(np.float64))
    stok = torch.cat([Tt[:, seg[1]:seg[2]].reshape(64, 8, 21, 256).mean(2), Tt[:, seg[4]:seg[5]].mean(1, keepdim=True)], 1)
    st = torch.gather(stok, 1, fl["slot"].clamp(0, 8)[..., None].expand(-1, -1, 256))
    with torch.no_grad():
        o1 = m(x0, q, Tt, traj, fl, st); o0 = ref(x0, q, Tt)
        gg = m.ggs(traj, fl, st)
    check("T3 게이트 0 → G 출력 비트 동일", torch.equal(o1[0], o0[0]) and torch.equal(o1[1], o0[1]))
    with torch.no_grad():
        m.g_gate.fill_(1.0); g1 = m.ggs(traj, fl, st)
        fz = dict(fl); fz["valid"] = torch.zeros_like(fl["valid"]); gz = m.ggs(traj, fz, st)
    check("T3b 게이트 1: 가지 출력이 장에 의존(실제 ≠ 비움)", float((g1 - gz).abs().max()) > 1e-3 and float(gg.abs().max()) == 0.0)
    check("T3c 비움 장: 후보 간 가지 출력 동일(렌더 0)", float((gz - gz[:, :1]).abs().max()) < 1e-12)
    # T3d 기울기: 가지 매개변수에 기울기가 흐른다
    m.g_gate.data.zero_(); m.train()
    o = m(x0, q, Tt, traj, fl, st); o[0].sum().backward()
    check("T3d 0 게이트에서도 g_gate 기울기 ≠ 0", float(m.g_gate.grad.abs().sum()) > 0)

    # T4 장 기하
    for sp in ("train", "val"):
        f = GF.load_field(os.path.join(HG.FIELD, f"teacher_{sp}.npz"))
        r = np.linalg.norm(f["mean0"].astype(np.float64), axis=-1); key = np.where(f["valid"], r, np.inf)
        srt = (np.diff(key, axis=1) >= 0) | ~np.isfinite(np.diff(key, axis=1))
        ok = all(np.isfinite(f[k]).all() for k in ("mean0", "vel", "cov0", "grow", "op", "geom"))
        ev = np.linalg.eigvalsh(f["cov0"][f["valid"]].astype(np.float64)).min()
        check(f"T4 {sp}: 유한·앞→뒤 정렬·공분산 양정치·α∈[0,1]", ok and srt.all() and ev > 0 and f["op"].min() >= 0 and f["op"].max() <= 1,
              f"물체 칸 {np.isin(f['kind'], range(10)).sum(1)[:0].size or (f['valid'] & (f['kind'] < 10)).sum(1).mean():.2f}/표본, 지도 {(f['valid'] & (f['kind'] >= 10)).sum(1).mean():.2f}, λmin {ev:.3f}")

    # T5 train 진단(판정 아님): 자차 상자 칸 최대 A 의 충돌 라벨 AUROC, 실제 vs 섞기
    from sklearn.metrics import roc_auc_score
    ev_i = np.where(zt["ev"])[0][::4]
    col = (zt["COL"][ev_i].max(-1) > 0).reshape(-1)
    d = np.load(os.path.join(HG.FIELD, "donor_train.npy"))
    out = {}
    for name, rows in (("real", ev_i), ("shuf", d[ev_i])):
        fl2 = {k: torch.as_tensor(ft[k][rows]) for k in ("mean0", "vel", "cov0", "grow", "op", "valid")}
        As = []
        with torch.no_grad():
            for b in range(0, len(ev_i), 256):
                sl = slice(b, b + 256)
                _, A = GF.render_weights(torch.as_tensor(zt["reg"][ev_i[sl]]), {k: v[sl] for k, v in fl2.items()})
                As.append(A[..., -1].max(-1).values.numpy())
        out[name] = roc_auc_score(col, np.concatenate(As).reshape(-1))
    check("T5 train 진단: 자차 상자 칸 A 충돌 AUROC 실제 > 섞기", out["real"] > out["shuf"], f"실제 {out['real']:.3f} 섞기 {out['shuf']:.3f} (양성 {int(col.sum())})")
    print(f"결과 {sum(OK)}/{len(OK)}", flush=True)
    if not all(OK):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
