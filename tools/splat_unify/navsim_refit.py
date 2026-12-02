# 신규(2026-12-02): NAVSIM splat 통일 — 선택 스택 tune 재적합과 held2 1 회 판정(docs/splat_unify_navsim_prereg_20261202.md). 기존 소스 무수정.
"""스택(안전 필터 규칙 A → EC 벌점 선택 → 교체 판정기 pcm_ag_lang θ0)의 코드·설정·학습 절차는 현 NAVSIM 최종(91.08)과 같고,
상류 점수만 box 재채점 → 공유 splat 점수로 바꾼다:
  resc_m = splat_score(raw16_m, splatP16_m, λ=1)   (models/common/splat_rescore_shared.py, 모델 내부와 같은 float32 식)
  veto_m = False(splat 에는 −999 거부가 없다), sel = argmax resc.
splatP16 = 재덤프(results/splat_unify_20261202/navsim_dump/*/modes.npz)의 모델 내부 값. 재덤프의 raw16·resc16·modes16 이 판정 자료와 비트 같아야 한다(단언).
안전 헤드: 입력의 거부 열이 splat 에서 상수(0)가 되므로 같은 학습 창·같은 설정으로 거부 열 0 으로 다시 학습(heads 명령).
명령
  heads --seed s : 원 heads_x 의 학습 폴더·설정 그대로, veto = 0 → navsim_refit/heads_s{s}/heads.pt
  fit            : tune ext 3 시드(splat 보기 + 새 헤드)로 판정기 재학습(3 시드 행 묶음) → navsim_refit/models.pkl
  judge          : held2 1 회(judge.json 있으면 거부, 사전 등록 해시 확인) — 현 최종(box 스택) vs splat 스택 + 상류만 비교
"""
import argparse
import hashlib
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 산출
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ("navsim/epdms91", "navsim/epdms92", "navsim/epdms92_lang", "navsim/epdms90", "navsim/ec_consistency", "navsim/safety_scorer"):
    sys.path.insert(0, os.path.join(ROOT, "tools", p))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim_teacher_rerank"))
import common92 as K  # noqa: E402
import fastsw as FS  # noqa: E402
import tune_ag as T  # noqa: E402
import lang_lib as LL  # noqa: E402
import held_ag as HA  # noqa: E402
from common92 import E, SL, TS  # noqa: E402
import importlib.util  # noqa: E402
_sp = importlib.util.spec_from_file_location("splat_rescore_shared", os.path.join(ROOT, "models/common/splat_rescore_shared.py"))
_sh = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_sh)   # 패키지 __init__(모델 전체) 없이 공유 함수만
SHARED, splat_score = _sh.SHARED, _sh.splat_score

RD = os.path.join(ROOT, "results/splat_unify_20261202/navsim_dump")
OUT = os.path.join(ROOT, "results/splat_unify_20261202/navsim_refit")
TRW = os.path.join(ROOT, "results/navsim_teacher_rerank_20261202")
PREREG = os.path.join(ROOT, "docs/splat_unify_navsim_prereg_20261202.md")
PREREG_SHA = os.path.join(ROOT, "results/splat_unify_20261202/navsim_prereg.sha256")
VARIANT = "pcm_ag_lang"; THETA = 0.0; SEEDS = (0, 1, 2)
CUR_MODELS = os.path.join(ROOT, "results/navsim_epdms91_20261130/held/models.pkl")
LAM = SHARED["penalty"]


def check_prereg():
    want = open(PREREG_SHA).read().split()[0]
    got = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"사전 등록 해시 불일치 {got} ≠ {want}")


def redump(names):
    tok, P, raw, resc, md = [], [], [], [], []
    for n in names:
        dd = os.path.join(RD, n)
        if not os.path.exists(os.path.join(dd, "DONE")):
            raise SystemExit(f"{dd} DONE 없음")
        m = np.load(os.path.join(dd, "modes.npz"))
        tok.append(m["tokens"].astype(str)); P.append(m["splatP16"]); raw.append(m["raw16"]); resc.append(m["resc16"]); md.append(m["modes16"])
    return np.concatenate(tok), np.concatenate(P), np.concatenate(raw), np.concatenate(resc), np.concatenate(md)


def splat_view(d, names):
    """d(box 판정 자료) → splat 보기 사본. 재덤프가 d 와 같은 모델 출력인지 비트 단언."""
    tok, P, raw, resc, md = redump(names)
    ix = {t: i for i, t in enumerate(tok)}
    if len(ix) != len(tok):
        raise RuntimeError("재덤프 token 중복")
    j = np.array([ix[t] for t in d["tokens"]])
    tr = ((md[j].astype(np.float32) - SL.C.NORM_OFFSET) / SL.C.NORM_SCALE).reshape(len(j), 16, 16)
    if not (np.array_equal(raw[j].astype(np.float64), d["raw"]) and np.array_equal(resc[j].astype(np.float64), d["resc"]) and np.array_equal(tr, d["traj"])):
        raise RuntimeError("재덤프 raw16/resc16/궤적이 판정 자료와 비트 단위로 다르다")
    Pj = P[j]
    if not (np.isfinite(Pj).all() and (Pj >= 0).all() and (Pj <= 1).all()):
        raise RuntimeError("splatP16 범위 이상")
    s = splat_score(torch.from_numpy(raw[j].astype(np.float32)), torch.from_numpy(Pj.astype(np.float32)), LAM).numpy().astype(np.float64)
    d2 = dict(d)
    d2["resc"] = s
    d2["veto"] = np.zeros_like(d["veto"], dtype=bool)
    d2["sel"] = np.argmax(s, 1)
    d2["splatP"] = Pj.astype(np.float64)
    return d2


def heads_path(s):
    return os.path.join(OUT, f"heads_s{s}", "heads.pt")


def cmd_heads(seed):
    import common as C   # safety_scorer/common.py
    import train_heads as TH
    src = os.path.join(TS.HEADS[seed], "heads_x", "heads.pt")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    out = os.path.dirname(heads_path(seed))
    if os.path.exists(heads_path(seed)):
        raise SystemExit(f"{heads_path(seed)} 있음")
    orig = C.load_dir

    def load_dir_noveto(p):   # splat 에는 거부가 없다 → 헤드 입력 거부 열 = 0(그 밖의 입력·라벨 그대로)
        x = orig(p); x["veto"] = np.zeros_like(x["veto"], dtype=bool); return x
    C.load_dir = load_dir_noveto
    TH.C.load_dir = load_dir_noveto
    argv = ["train_heads.py", "--train", *ck["train_dirs"], "--out", out, "--epochs", str(ck["epochs"]), "--lr", str(ck["lr"]),
            "--wd", str(ck["wd"]), "--batch", str(ck["batch"]), "--seed", str(ck["seed"]), "--threads", "12"]
    if int(ck.get("n_extra", 0)):
        argv.append("--extra")
    print("[heads]", " ".join(argv), flush=True)
    sys.argv = argv
    TH.main()


def load_tune_splat(s, ec_model):
    d, EC, risk, p, pen, rule = HA.load_full("cur", s, "tune", ec_model)
    d2 = splat_view(d, [f"tune_s{s}_a", f"tune_s{s}_b"])
    risk2, p2 = E.safety_risk(d2, heads_path(s))
    return d, d2, EC, risk2, p2, pen, rule


def cmd_fit():
    out_p = os.path.join(OUT, "models.pkl")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 있음")
    check_prereg()
    cfg = T.VARIANTS[VARIANT]; gs = cfg["groups"]
    assert cfg["pool"] and not cfg["heads"]
    kw = dict(max_iter=T.H["max_iter"], lr=T.H["lr"], leaves=T.H["leaves"])
    ec_model, lam = K.ec_model_lam()
    rows, info = {}, {}
    t0 = time.time()
    for s in SEEDS:
        d, d2, EC, risk, p, pen, rule = load_tune_splat(s, ec_model)
        base = LL.sequential3(d2, risk, p, None, rule, pen, lam)
        P = FS.prep(d2, p, None)
        X, y, g = LL.train_rows3(d2, p, P, base, pen, EC, np.arange(len(d2["prev"])), gs)
        rows[s] = (X, y, d2["log"][g])
        info[s] = dict(n=len(d2["tokens"]), upstream_changed_vs_box=float((d2["sel"] != d["sel"]).mean()), rows=int(len(y)))
        print(f"[fit s{s}] 상류 선택 box 대비 바뀜 {info[s]['upstream_changed_vs_box']:.3f}, 학습 행 {len(y)} ({time.time() - t0:.0f}s)", flush=True)
        del d, d2, EC
    m = SL.fit_bag(np.concatenate([rows[s][0] for s in SEEDS]), np.concatenate([rows[s][1] for s in SEEDS]),
                   np.concatenate([rows[s][2] for s in SEEDS]), B=5, **kw)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(model=m, variant=VARIANT, theta=THETA, groups=list(gs), lam_splat=LAM, heads={s: heads_path(s) for s in SEEDS}, info=info,
                     trained_on="navtrain tune ext 전체(3 시드 행 묶음), splat 보기"), open(out_p, "wb"))
    print(f"[fit] 저장 {out_p} ({time.time() - t0:.0f}s)", flush=True)


def held2_ready():
    miss = []
    for s in SEEDS:
        dd = os.path.join(TRW, "held2", f"s{s}")
        for f in ("DONE", "score/scores.npz", "mapfeat.npz", "agfeat.npz"):
            if not os.path.exists(os.path.join(dd, f)):
                miss.append(os.path.join(dd, f))
        for n in ("a", "b"):
            if not os.path.exists(os.path.join(RD, f"held2_s{s}_{n}", "DONE")):
                miss.append(f"held2_s{s}_{n}/DONE")
    return miss


def cmd_judge():
    jp = os.path.join(OUT, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — held2 판정은 1 회")
    check_prereg()
    miss = held2_ready()
    if miss:
        raise SystemExit(f"held2 자료 없음 {miss}")
    import stack as TR   # tools/navsim_teacher_rerank/stack.py — held2 적재(읽기만)
    gs = tuple(T.VARIANTS[VARIANT]["groups"])
    ec_model, lam = K.ec_model_lam()
    cur = pickle.load(open(CUR_MODELS, "rb"))
    new = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
    R = dict(seeds={}); per = {}; logs = toks = None
    t0 = time.time()
    for s in SEEDS:
        d, EC, risk, p, pen, rule = TR.load_held2(s, ec_model)
        assert cur[s]["variant"] == VARIANT and str(cur[s]["theta"]) in ("0", "0.0") and cur[s]["pca"] is None
        d2 = splat_view(d, [f"held2_s{s}_a", f"held2_s{s}_b"])
        risk2, p2 = E.safety_risk(d2, heads_path(s))
        picks = dict(raw=np.argmax(d["raw"], 1), box_up=d["sel"].copy(), splat_up=d2["sel"].copy(),
                     cur=LL.sequential3(d, risk, p, FS.prep(d, p, None), rule, pen, lam, cur[s]["model"], THETA, gs, "riskcap"),
                     splat_stack=LL.sequential3(d2, risk2, p2, FS.prep(d2, p2, None), rule, pen, lam, new["model"], THETA, gs, "riskcap"))
        r = {}
        for k, pk in picks.items():
            o, e, _ = E.evaluate(d, pk, EC)
            r[k] = o; per.setdefault(k, []).append(e * 100)
            r[f"changed_vs_cur_{k}"] = float((pk != picks["cur"]).mean())
        R["seeds"][f"s{s}"] = r
        if toks is not None:
            assert np.array_equal(toks, d["tokens"])
        toks = d["tokens"]; logs = d["log"]
        print(f"[s{s}] " + " ".join(f"{k} {r[k]['epdms']:.3f}" for k in picks) + f" ({time.time() - t0:.0f}s)", flush=True)
        del d, d2, EC
    g = lambda k: np.array([R["seeds"][f"s{s}"][k]["epdms"] for s in SEEDS])
    mean = lambda k: np.mean(per[k], 0)
    dC = g("splat_stack") - g("cur")
    bc = E.cluster_boot(mean("cur") / 100, mean("splat_stack") / 100, logs)
    bu = E.cluster_boot(mean("box_up") / 100, mean("splat_up") / 100, logs)
    verdict = "개선" if bc["ci"][0] > 0 else ("비열등" if (dC.mean() >= -0.10 and bc["ci"][0] >= -0.30) else "악화")
    R.update(EPDMS={k: g(k).tolist() for k in per}, d_splat_stack_cur=dC.tolist(), boot_splat_stack_cur=bc, boot_splat_up_box_up=bu,
             verdict=verdict, time=time.strftime("%F %T"),
             rule="사전 등록 §4: Δ = splat 스택 − 현 최종(box 스택), held2 3 시드 평균·로그 부트스트랩 95 %. 개선 = 하한 > 0, "
                  "비열등 = 평균 ≥ −0.10 & 하한 ≥ −0.30, 그 밖 = 악화. 판정과 무관하게 navtest·navhard 1 회 측정·그대로 보고(통일은 사용자 결정).")
    json.dump(R, open(jp, "w"), indent=1, ensure_ascii=False)
    print(f"[판정] splat 스택 {g('splat_stack').mean():.3f} vs 현 최종 {g('cur').mean():.3f} Δ {dC.round(3)} CI {bc['ci']} → {verdict}; "
          f"상류만 splat {g('splat_up').mean():.3f} vs box {g('box_up').mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["heads", "fit", "judge"]); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "heads":
        check_prereg(); cmd_heads(a.seed)
    elif a.cmd == "fit":
        cmd_fit()
    else:
        cmd_judge()


if __name__ == "__main__":
    main()
