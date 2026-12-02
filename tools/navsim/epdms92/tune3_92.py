# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 3 단계 관문 G2 — tune2_92.py 사본. 수정: 안전 헤드 변형을 nn3 교차 적합 표(gate3_tables.py 산출)로 바꾼 heads_nn·heads_nn_pc 추가.
# (docs/navsim_epdms92_stage3_20261130.md §0.4) 아래는 원본 머리말.
"""tune92.py 와 같은 절차(로그 2 겹 교차 적합, 인과 순차 평가, bag 5)에 --model cur|new 와 'map' 특징 묶음·지도 안전 헤드(heads_map)를 더한 판.
기준 비교값은 같은 코드로 다시 잰 현재 최종 파이프라인(--model cur, ref|0.01). 결과의 'abs' = 그 설정의 tune ext 절대 EPDMS(EC 포함 사슬 평가).
heads_map: 규칙 A 위험을 (nc 원래, dac 지도 GBDT, ttc 원래, ddc 지도 GBDT) 로 바꾼 파이프라인(τ0.2 δ0.1 고정) + ref 판정기.
  지도 헤드는 바깥 겹마다 학습 겹 안쪽 2 겹 교차 적합 값(판정기 학습 행)·학습 겹 전체 학습 값(시험 행) — fastsw.stack_table 과 같은 꼴.
  θ='inf' 행 = 지도 헤드 규칙 A + EC 선택만(판정기 없음).
held·navtest 안 읽음. 사용: $NAVSIM_PY tools/navsim/epdms92/tune2_92.py --model new --variants ref map --out <dir>
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
import stage2_lib as S2  # noqa: E402
from common92 import E, SL  # noqa: E402

BASEG = ("risk", "score", "len", "traj", "ego", "ecpen")
H = dict(leaves=63, max_iter=400, lr=0.05)
VARIANTS = {
    "ref": dict(groups=BASEG + ("feat",), pool=False, heads=False),
    "map": dict(groups=BASEG + ("feat", "map"), pool=False, heads=False),
    "pool_ctx": dict(groups=BASEG + ("featcos", "ctx"), pool=True, heads=False),
    "pool_ctx_map": dict(groups=BASEG + ("featcos", "ctx", "map"), pool=True, heads=False),
    "heads_map": dict(groups=BASEG + ("feat",), pool=False, heads=True),
    # 수정(2026-11-30): 3 단계 — nn3 위험 + ref 판정기 / + pool_ctx_map 판정기
    "heads_nn": dict(groups=BASEG + ("feat",), pool=False, heads="nn"),
    "heads_nn_pc": dict(groups=BASEG + ("featcos", "ctx", "map"), pool=True, heads="nn"),
}
NN_TABLES = "results/navsim_epdms92_stage3_20261130/tables"


def nn_pk(seed, k, d):
    """수정(2026-11-30): gate3_tables.py 표 → p' (n,16,4) = (nc, dac, ttc, ddc). 학습 겹 = 안쪽 바깥 예측, 시험 겹 = 학습 겹 전체 학습 망."""
    import scorer3 as N3
    z = np.load(os.path.join(NN_TABLES, f"nn_s{seed}_k{k}.npz"))
    if not np.array_equal(z["tokens"], d["tokens"]):
        raise RuntimeError(f"nn 표 s{seed} k{k} token 순서 불일치")
    return N3.pcols(z["P"])
THETAS = [0.0, 0.005, 0.01, 0.02, 0.03]


def subview(X, te, p_k, risk_k):
    d = X["d"]; n = len(X["base"])
    sub = {kk: (vv[te] if isinstance(vv, np.ndarray) and len(vv) == n else vv) for kk, vv in d.items()}
    remap = -np.ones(n, int); remap[np.where(te)[0]] = np.arange(te.sum())
    sub["prev"] = np.where(d["prev"][te] >= 0, remap[np.maximum(d["prev"][te], 0)], -1)
    assert (sub["prev"][d["prev"][te] >= 0] >= 0).all()
    return sub, p_k[te], risk_k[te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cur", "new"])
    ap.add_argument("--variants", nargs="+", default=["ref", "map"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--bag", type=int, default=5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--thetas", type=float, nargs="+", default=THETAS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", type=int, default=0, help="코드 경로 시험 전용: 로그 앞 N 개만(결과는 판정에 안 씀)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ec_model, lam = K.ec_model_lam()
    need_pool = any(VARIANTS[v]["pool"] for v in a.variants)
    load_seeds = sorted(set(a.seeds) | ({0, 1, 2} if need_pool else set()))
    S = {}
    for s in load_seeds:
        d, EC, risk, p, pen, rule = S2.load(a.model, s, "tune", ec_model, smoke=a.smoke)
        pos = FS.positions(d)
        base = FS.sequential(d, risk, p, None, rule, pen, lam, pos=pos)
        assert np.array_equal(base, S2.sequential2(d, risk, p, None, rule, pen, lam, pos=pos))
        if s == load_seeds[0]:
            assert np.array_equal(base, SL.run_sequential(d, risk, p, rule, pen, lam)), "벡터 기준 선택 ≠ switch_lib"
        bo, be, _ = E.evaluate(d, base, EC)
        fold = np.array([SL.fold_of(lg, a.k) for lg in d["log"]])
        S[s] = dict(d=d, EC=EC, risk=risk, p=p, pen=pen, rule=rule, pos=pos, base=base, bo=bo, be=be, fold=fold)
        print(f"[{a.model} s{s}] token {len(base)} 기준 c {bo['epdms']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if need_pool:
        for s in load_seeds[1:]:
            assert np.array_equal(S[s]["d"]["tokens"], S[load_seeds[0]]["d"]["tokens"])
    gpath = os.path.join(a.out, "grid.json")
    grid = json.load(open(gpath)) if os.path.exists(gpath) else {}
    grid.update({f"base_s{s}": S[s]["bo"] for s in a.seeds})
    grid["model"] = a.model
    for v in a.variants:
        cfg = VARIANTS[v]; gs = cfg["groups"]
        kw = dict(max_iter=H["max_iter"], lr=H["lr"], leaves=H["leaves"])
        ths = list(a.thetas) + (["inf"] if cfg["heads"] else [])
        picks = {s: {th: S[s]["base"].copy() for th in ths} for s in a.seeds}
        for k in range(a.k):
            views = {}
            train_seeds = [0, 1, 2] if cfg["pool"] else a.seeds
            for t in train_seeds:
                X = S[t]
                tr = np.where(X["fold"] != k)[0]; te = np.where(X["fold"] == k)[0]
                if cfg["heads"] == "nn":   # 수정(2026-11-30): nn3 표
                    pk = nn_pk(t, k, X["d"])
                    assert np.isfinite(pk).all()
                    rk = 1 - np.prod(1 - pk, -1)
                    bk = S2.sequential2(X["d"], rk, pk, None, X["rule"], X["pen"], lam, pos=X["pos"])
                elif cfg["heads"]:
                    P0 = FS.prep(X["d"], X["p"], None)
                    pk, _ = S2.mheads_table(X["d"], X["p"], P0, tr, te, X["d"]["log"])
                    assert np.isfinite(pk).all()
                    rk = 1 - np.prod(1 - pk, -1)
                    bk = S2.sequential2(X["d"], rk, pk, None, X["rule"], X["pen"], lam, pos=X["pos"])
                else:
                    pk, rk, bk = X["p"], X["risk"], X["base"]
                views[t] = (pk, rk, bk, tr, te)

            def rows_of(t):
                X = S[t]; pk, rk, bk, tr, te = views[t]
                pca = SL.fit_pca(X["d"]["feat"][tr]) if "feat" in gs else None
                P = FS.prep(X["d"], pk, pca)
                Xm, y, g = S2.train_rows2(X["d"], pk, P, bk, X["pen"], X["EC"], tr, gs)
                return Xm, y, X["d"]["log"][g], pca
            models = {}
            if cfg["pool"]:
                parts = [rows_of(t) for t in train_seeds]
                mdl = SL.fit_bag(np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]),
                                 np.concatenate([q[2] for q in parts]), B=a.bag, **kw)
                for s in a.seeds:
                    models[s] = (mdl, None)
            else:
                for s in a.seeds:
                    Xm, y, gl, pca = rows_of(s)
                    models[s] = (SL.fit_bag(Xm, y, gl, B=a.bag, **kw), pca)
            print(f"[{a.model} {v}] 겹 {k} 학습 끝 ({time.time() - t0:.0f}s)", flush=True)
            for s in a.seeds:
                X = S[s]; pk, rk, bk, tr, te_i = views[s]
                te = X["fold"] == k
                sub, psub, rsub = subview(X, te, pk, rk)
                mdl, pca = models[s]
                P = FS.prep(sub, psub, pca)
                pos = FS.positions(sub)
                for th in ths:
                    if th == "inf":
                        picks[s][th][te] = S2.sequential2(sub, rsub, psub, None, X["rule"], X["pen"][te], lam, pos=pos)
                        assert np.array_equal(picks[s][th][te], bk[te])
                    else:
                        picks[s][th][te] = S2.sequential2(sub, rsub, psub, P, X["rule"], X["pen"][te], lam, mdl, th, gs, "riskcap", pos=pos)
        for s in a.seeds:
            X = S[s]
            for th in ths:
                o, e, _ = E.evaluate(X["d"], picks[s][th], X["EC"])
                bt = E.cluster_boot(X["be"], e, X["d"]["log"], n=2000)
                rec = dict(abs=o["epdms"], d_epdms=o["epdms"] - X["bo"]["epdms"], ci=bt["ci"], switch=float((picks[s][th] != X["base"]).mean() * 100),
                           sub={q: o[q] for q in ("nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec")},
                           **{f"d_{q}": o[q] - X["bo"][q] for q in ("nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec")})
                grid.setdefault(f"{v}|{th}", {})[f"s{s}"] = rec
                np.save(os.path.join(a.out, f"pick_{v}_{th}_s{s}.npy"), picks[s][th])
                print(f"[{a.model} s{s}] {v}|{th:<6} abs {o['epdms']:.3f} Δc {rec['d_epdms']:+.3f} 교체 {rec['switch']:.1f}% "
                      f"NC {rec['d_nc']:+.2f} DAC {rec['d_dac']:+.2f} DDC {rec['d_ddc']:+.2f} EP {rec['d_ep']:+.2f} TTC {rec['d_ttc']:+.2f} EC {rec['d_ec']:+.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        json.dump(grid, open(gpath, "w"), indent=1, ensure_ascii=False)
    print("TUNE2_DONE", flush=True)


if __name__ == "__main__":
    main()
