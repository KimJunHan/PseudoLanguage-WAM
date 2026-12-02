# 신규(2026-12-01): T3-G — tools/navsim/epdms91/tune_ag.py 사본. 수정: 교사 물체 Gaussian splat·학생 splat 융합 특징 'sp'(실제 교사)·'spS'(섞인 교사)·
#   'spU'(학생 splat 열만) 묶음과 변형 pal_sp·pal_spS·pal_spU 추가(docs/teacher_linked_splat_meanflow_20261201.md §2.3). 원본 무수정. 아래는 사본 원본의 머리말.
# 신규(2026-11-30): NAVSIM EPDMS ≥ 91 — tools/navsim/epdms92_lang/tune_lang.py 사본. 수정: 모델 자체 예측 에이전트 특징 'ag'(agfeat.py) 묶음,
#   변형 pcm_ag·pcm_ag_lang·heads_ag_pcm 추가(docs/navsim_epdms91_20261130.md §0.4). 원본 무수정. 아래는 사본 원본의 머리말.
# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 관문 — tune2_92.py 사본. 수정: 교사 답 × 후보 기하 특징 'lang'/'langS'(섞기 대조) 묶음과
#   4 열 GBDT 안전 헤드(heads_lang·heads_lang_shuf·heads_nolang) 변형 추가 (docs/navsim_epdms92_lang_20261130.md §0.3). 아래는 원본 머리말.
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
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))   # 수정(2026-11-30): epdms92 공통부를 그대로 씀
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "epdms92_lang"))   # 수정(2026-11-30): 언어 경로 공통부
import common92 as K  # noqa: E402
import lang_lib as LL  # noqa: E402
import langfeat as LF  # noqa: E402
import fastsw as FS  # noqa: E402
import stage2_lib as S2  # noqa: E402
from common92 import E, SL  # noqa: E402

LL.LANG_KEYS["ag"] = "af"   # 수정(2026-11-30): feats3 가 'ag' 묶음을 [m, m − c] 로 붙이게(실행 중 등록, lang_lib 원본 무수정)
AGD = "results/navsim_epdms91_20261130/agentdump"
sys.path.insert(0, os.path.join(HERE, "..", "teacher_splat_mf"))   # 수정(2026-12-01): T3 splat
import splat_lib as SP  # noqa: E402
LL.LANG_KEYS.update(sp="spf", spS="spfS", spU="spfU")   # 수정(2026-12-01): T3 묶음 등록(lang_lib 원본 무수정)
SPD = "results/teacher_splat_mf_20261201/student"


def attach_sp(d, seed, A):
    """수정(2026-12-01): d["spf"]·d["spfS"]·d["spfU"]. 학생 점유 S 는 에이전트 덤프 poses16 으로 계산 → d["poses"] 와 비트 동일 단언."""
    tok, S, P = [], [], []
    for n_ in ("a", "b"):
        z = np.load(os.path.join(SPD, f"s{seed}_{n_}.npz")); m = np.load(os.path.join(AGD, f"s{seed}_{n_}", "modes.npz"))
        assert np.array_equal(z["tokens"], m["tokens"])
        tok.append(z["tokens"].astype(str)); S.append(z["S"]); P.append(m["poses16"])
    tok = np.concatenate(tok); ix = {t: i for i, t in enumerate(tok)}
    j = np.array([ix[t] for t in d["tokens"]])
    if not np.array_equal(np.concatenate(P)[j].astype(np.float64), d["poses"]):
        raise RuntimeError(f"s{seed}: 에이전트 덤프 poses16 이 판정 자료와 다르다")
    S = np.concatenate(S)[j].astype(np.float64)
    out = {}
    for key, rows in (("spf", LF.own_index(d, A)), ("spfS", LF.shuffle_index(d, A))):
        f = np.zeros((len(j), 16, SP.NF))
        for s0 in range(0, len(j), 2000):
            sl = slice(s0, s0 + 2000)
            T, Tt = SP.teacher_occ(d["poses"][sl], A["obj"][rows[sl]])
            f[sl] = SP.features(T, Tt, S[sl])
        out[key] = f
    d.update(spf=out["spf"], spfS=out["spfS"], spfU=out["spf"][..., SP.STUDENT_COLS].copy())
    for k in ("spf", "spfS", "spfU"):
        if not np.isfinite(d[k]).all():
            raise RuntimeError(f"비유한 {k}")
    return d


def attach_ag(d, seed):
    """d["af"] (n,16,NF). 에이전트 덤프의 궤적·rescore 가 판정 자료 d 와 비트 동일한지 단언(stage2_lib.attach_map 과 같은 검사)."""
    tok, af, tr, rs = [], [], [], []
    for n_ in ("a", "b"):
        dd = os.path.join(AGD, f"s{seed}_{n_}")
        z = np.load(os.path.join(dd, "agfeat.npz")); m = np.load(os.path.join(dd, "modes.npz"))
        assert np.array_equal(z["tokens"], m["tokens"])
        tok.append(z["tokens"].astype(str)); af.append(z["af"])
        tr.append(((m["modes16"].astype(np.float32) - SL.C.NORM_OFFSET) / SL.C.NORM_SCALE).reshape(len(m["tokens"]), 16, 16)); rs.append(m["resc16"])
    tok = np.concatenate(tok); ix = {t: i for i, t in enumerate(tok)}
    j = np.array([ix[t] for t in d["tokens"]])
    tr = np.concatenate(tr)[j]; rs = np.concatenate(rs)[j]
    if not (np.array_equal(tr, d["traj"]) and np.array_equal(rs.astype(np.float64), d["resc"])):
        raise RuntimeError(f"s{seed}: 에이전트 덤프 궤적/rescore 가 판정 자료와 다르다")
    d["af"] = np.concatenate(af)[j].astype(np.float64)
    if not np.isfinite(d["af"]).all():
        raise RuntimeError("비유한 에이전트 특징")
    return d

BASEG = ("risk", "score", "len", "traj", "ego", "ecpen")
H = dict(leaves=63, max_iter=400, lr=0.05)
VARIANTS = {
    "ref": dict(groups=BASEG + ("feat",), pool=False, heads=False),
    "map": dict(groups=BASEG + ("feat", "map"), pool=False, heads=False),
    "pool_ctx": dict(groups=BASEG + ("featcos", "ctx"), pool=True, heads=False),
    "pool_ctx_map": dict(groups=BASEG + ("featcos", "ctx", "map"), pool=True, heads=False),
    "heads_map": dict(groups=BASEG + ("feat",), pool=False, heads=True),
    # 수정(2026-11-30): 언어 경로 §0.3 — heads 값 = 안전 헤드 입력의 언어 키("lf" 실제, "lfS" 섞기, "none" 무언어)
    "lang": dict(groups=BASEG + ("feat", "lang"), pool=False, heads=False),
    "lang_shuf": dict(groups=BASEG + ("feat", "langS"), pool=False, heads=False),
    "pcm_lang": dict(groups=BASEG + ("featcos", "ctx", "map", "lang"), pool=True, heads=False),
    "pcm_lang_shuf": dict(groups=BASEG + ("featcos", "ctx", "map", "langS"), pool=True, heads=False),
    "heads_lang": dict(groups=BASEG + ("feat", "lang"), pool=False, heads="lf"),
    "heads_lang_shuf": dict(groups=BASEG + ("feat", "langS"), pool=False, heads="lfS"),
    "heads_nolang": dict(groups=BASEG + ("feat",), pool=False, heads="none"),
    # 수정(2026-11-30): EPDMS 91 §0.4 — 에이전트 특징 변형
    "pcm_ag": dict(groups=BASEG + ("featcos", "ctx", "map", "ag"), pool=True, heads=False),
    "pcm_ag_lang": dict(groups=BASEG + ("featcos", "ctx", "map", "ag", "lang"), pool=True, heads=False),
    "heads_ag_pcm": dict(groups=BASEG + ("featcos", "ctx", "map", "ag"), pool=True, heads="af"),
    # 수정(2026-12-01): T3 §2.3 — 현 최고(pcm_ag_lang) + splat 묶음
    "pal_sp": dict(groups=BASEG + ("featcos", "ctx", "map", "ag", "lang", "sp"), pool=True, heads=False),
    "pal_spS": dict(groups=BASEG + ("featcos", "ctx", "map", "ag", "lang", "spS"), pool=True, heads=False),
    "pal_spU": dict(groups=BASEG + ("featcos", "ctx", "map", "ag", "lang", "spU"), pool=True, heads=False),
}
ANS = "results/navsim_epdms92_lang_20261130/teacher_ans_tuneheld.npz"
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
        # 수정(2026-11-30): 교사 답 특징(실제·섞기) 붙이기
        A = dict(np.load(ANS))
        d["lf"] = LF.lang_features(d, LF.own_index(d, A), A)
        d["lfS"] = LF.lang_features(d, LF.shuffle_index(d, A), A)
        attach_ag(d, s)   # 수정(2026-11-30): 에이전트 특징
        attach_sp(d, s, A)   # 수정(2026-12-01): T3 splat 특징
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
        oof = {}
        for k in range(a.k):
            views = {}
            train_seeds = [0, 1, 2] if cfg["pool"] else a.seeds
            for t in train_seeds:
                X = S[t]
                tr = np.where(X["fold"] != k)[0]; te = np.where(X["fold"] == k)[0]
                if cfg["heads"] in ("lf", "lfS", "none", "af"):   # 수정(2026-11-30): "af" = 에이전트 특징 헤드   # 수정(2026-11-30): 4 열 GBDT 헤드(언어 키별)
                    P0 = FS.prep(X["d"], X["p"], None)
                    pk = LL.lheads_table(X["d"], X["p"], P0, tr, te, X["d"]["log"], None if cfg["heads"] == "none" else cfg["heads"])
                    assert np.isfinite(pk).all()
                    oof.setdefault(t, np.full(pk.shape, np.nan))[te] = pk[te]
                    rk = 1 - np.prod(1 - pk, -1)
                    bk = LL.sequential3(X["d"], rk, pk, None, X["rule"], X["pen"], lam, pos=X["pos"])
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
                Xm, y, g = LL.train_rows3(X["d"], pk, P, bk, X["pen"], X["EC"], tr, gs)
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
                        picks[s][th][te] = LL.sequential3(sub, rsub, psub, None, X["rule"], X["pen"][te], lam, pos=pos)
                        assert np.array_equal(picks[s][th][te], bk[te])
                    else:
                        picks[s][th][te] = LL.sequential3(sub, rsub, psub, P, X["rule"], X["pen"][te], lam, mdl, th, gs, "riskcap", pos=pos)
        for t, arr in oof.items():   # 수정(2026-11-30): G1 진단용 바깥 OOF 헤드 확률
            np.savez(os.path.join(a.out, f"heads_oof_{v}_s{t}.npz"), P=arr, tokens=S[t]["d"]["tokens"])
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
    print("TUNE_AG_DONE", flush=True)


if __name__ == "__main__":
    main()
