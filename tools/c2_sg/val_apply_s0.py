# 신규(2026-12-03 19:3x): 사용자 지시 '3 시드 절대 하지 마라, 한 번만' — val_apply.py 사본, 시드 0 단일 실행(사전 등록 덧붙임 6).
# (원본 머리) C2-SG val 1 회 확인(사전 등록 덧붙임 5). 재학습 없음 — refit 모델(T s0/1/2)·판정 때 (w1, w2) 를 그대로 적용.
"""판정: PASS = R(L2, T − base) ∧ 3 시드 평균 ΔCOL ≤ 0.0001 (val 미래 GT 완비 표본, 장면 부트스트랩).
보고 전용: 재선택 머리 G(head_s{s}_G.pth) 를 scenereset val 기록에 적용한 L2·충돌, G 점수 + 같은 (w1, w2) C2-SG 항(척도 미보정).
산출 results/c2_sg_20261203/val/judge_val.json (이미 있으면 거부). 사용: python tools/c2_sg/val_apply.py"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V = os.path.join(ROOT, "results/c2_sg_20261203/val")
os.environ["C2SG_OUT"] = os.path.join(V, "data")
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from tools.c2_sg import sg  # noqa: E402
from tools.c2_sg.decide import boot  # noqa: E402

SEEDS = (0,)  # 수정: 덧붙임 6 — 시드 0 하나
COL_TOL = 0.0001
J = os.path.join(ROOT, "results/c2_sg_20261203")


def g_head(seed, zv_path):
    """보고 전용: 통과본 재선택 머리 G 를 새 val prep 에 적용 → (l2hat, pcol, mu)."""
    import tools.nusc_teacher_rerank.head as RH
    zt = RH.load(seed, "train"); zv = dict(np.load(zv_path))
    fin = np.load(os.path.join(RH.W, f"final_s{seed}_G.npz"))
    T = RH.load_T()
    dt = RH.Data(zt, "G", T); dv = RH.Data(zv, "G", T, stats=dt.stats)
    seg = np.load(os.path.join(RH.W, "teacher", "meta.npz"))["seg"]
    m = RH.build_model("G", dt.x0.shape[-1], seg).cuda()
    m.load_state_dict(torch.load(os.path.join(RH.W, f"head_s{seed}_G.pth"), map_location="cuda")); m.eval()
    L, P = [], []
    with torch.no_grad():
        for b in range(0, len(zv["tokens"]), 1024):
            x0, q, t, _, _ = dv.batch(np.arange(b, min(len(zv["tokens"]), b + 1024)))
            a1, a2 = m(x0, q, t); L.append(a1.cpu().numpy()); P.append(torch.sigmoid(a2).cpu().numpy())
    del T; torch.cuda.empty_cache()
    return np.concatenate(L), np.concatenate(P), float(fin["mu"])


def main():
    os.chdir(ROOT)
    out_p = os.path.join(V, "judge_val_s0.json")  # 수정: 덧붙임 6
    if os.path.exists(out_p):
        sys.exit("judge_val.json 이미 있음")
    dev = "cuda"
    per, d_l2, d_col, scenes, hn = {}, [], [], [], {}
    for s in SEEDS:
        w = json.load(open(os.path.join(J, f"T_s{s}", "info.json")))["choice"]
        D = sg.Data(s, "T", dev)
        ev = np.where(D.np["ev"].astype(bool))[0]
        m = sg.Model("T").to(dev)
        m.load_state_dict(torch.load(os.path.join(J, "refit", f"T_s{s}", "model.pt"), map_location=dev)); m.eval()
        P, Ah, _ = sg.predict(m, D, ev, dev)
        reg = torch.as_tensor(D.np["reg"][ev])
        risk = sg.ego_probe_risk(P, reg); dist = sg.l2w(reg, Ah[:, None])
        L2, COL, base = D.np["L2"][ev], D.np["COL"][ev], D.np["base"][ev]
        sel = sg.correct(base, risk, dist, w["w1"], w["w2"]); selb = base.argmax(1)
        ar = np.arange(len(ev))
        l2w = (L2[ar, sel] * sg.WT).sum(1); l2b = (L2[ar, selb] * sg.WT).sum(1)
        cw = (COL[ar, sel].astype(np.float64) * sg.WT).sum(1); cb = (COL[ar, selb].astype(np.float64) * sg.WT).sum(1)
        d_l2.append(l2w - l2b); d_col.append(float(cw.mean() - cb.mean())); scenes.append(D.np["scene"][ev])
        G = sg.fut_err(P, torch.cat([D.batch(ev[k:k + 512])["occ"].cpu() for k in range(0, len(ev), 512)])[:, 1:])
        rec = dict(w=dict(w1=w["w1"], w2=w["w2"]), n=int(len(ev)), T_L2=sg.plan_metrics(L2, COL, sel)[0], T_col=sg.plan_metrics(L2, COL, sel)[1],
                   base_L2=sg.plan_metrics(L2, COL, selb)[0], base_col=sg.plan_metrics(L2, COL, selb)[1], T_e_iou=float(G[0].mean()))
        # 보고 전용: G 머리
        lh, pc, mu = g_head(s, os.path.join(V, f"prep_s{s}_val.npz"))
        lh, pc = lh[ev], pc[ev]
        selg = (lh + mu * pc).argmin(1)
        sgc = (-(lh + mu * pc) + w["w1"] * np.log(np.clip(1 - risk.numpy(), 1e-3, None)) - w["w2"] * dist.numpy()).argmax(1)
        rec.update(G_L2=sg.plan_metrics(L2, COL, selg)[0], G_col=sg.plan_metrics(L2, COL, selg)[1],
                   G_plus_C2SG_L2=sg.plan_metrics(L2, COL, sgc)[0], G_plus_C2SG_col=sg.plan_metrics(L2, COL, sgc)[1])
        per[f"s{s}"] = rec
        print(f"[val s{s}] {rec}", flush=True)
        del D, m; torch.cuda.empty_cache()
    means = [float(x.mean()) for x in d_l2]
    lo, hi = boot(d_l2, scenes)
    r_ok = (np.mean(means) < 0) and (hi < 0)  # 수정: 덧붙임 6 — 단일 실행 = 평균 < 0 ∧ 부트스트랩 상한 < 0
    c_ok = float(np.mean(d_col)) <= COL_TOL
    res = dict(dL2_seed=means, dL2_mean=float(np.mean(means)), ci95=[lo, hi], n_neg=int(sum(x < 0 for x in means)), dCOL_seed=d_col,
               dCOL_mean=float(np.mean(d_col)), R=bool(r_ok), safety=bool(c_ok), PASS=bool(r_ok and c_ok), per_seed=per,
               note="G_* 는 보고 전용(판정 밖), G_plus_C2SG 는 척도 미보정")
    json.dump(res, open(out_p, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
