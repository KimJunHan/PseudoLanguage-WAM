# 수정(2026-11-20): NAVSIM 후보 선택기 학습·보류 평가 — 신규 파일(기존 소스 무수정).
"""시드 하나의 navtrain 학습 덤프(30,000 창)로 Selector 를 학습하고, 보류 5,000 창에서 단 한 번 비교한다.
분할(안전 필터와 같은 사전 고정 규칙): 학습 창 중 token sha256 % 10 == 0 은 보정 분할 — 선택 규칙(기대 EPDMS vs 모델 점수 결합 가중 α)을
  여기서만 고른다. 고정 에폭(조기 종료 없음). 보류 창은 마지막에 한 번만 읽는다(--heldout 이 주어질 때).
손실: 곱 항 실패 BCE + 가중 항 값 BCE(연속 목표) + listwise CE(softmax(예측 기대 EPDMS/τ) 대 softmax(라벨 EPDMS/τ)), τ 0.05.
비교 기준(보류): 모델 선택(sel), 배치된 안전 필터(--filter-heads·--filter-rule, 있으면), 새 선택기, 16 중 최선(상한). 장면 bootstrap 2,000 회.
사용: python train_selector.py --train <dir>... --heldout <dir> --out <dir> [--filter-heads heads.pt --filter-rule rule_chosen.json]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "safety_scorer"))
import common as C  # noqa: E402
import rules as RU  # noqa: E402
import selector as S  # noqa: E402

ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)   # 최종 점수 = 기대 EPDMS + α·softmax(모델 원시 logit) — 보정 분할에서만 고른다


def calib_mask(tokens):
    return np.array([int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little") % 10 == 0 for t in tokens])


def sub_idx(d, m):
    return {k: v[m] for k, v in d.items()}


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def final_score(fl, rl, raw, alpha):
    return S.expected_epdms(fl, rl) + alpha * softmax(raw, 1)


def mean_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[b].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def diff_ci(a, b, n_boot=2000, seed=0):
    return mean_ci(a - b, n_boot, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--filter-heads", default=None)
    ap.add_argument("--filter-rule", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} 가 비어 있지 않다")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tr = C.concat([C.load_dir(x) for x in a.train])
    chk = S.epdms_from_sub(tr["sub"])
    if np.abs(chk - tr["epdms"]).max() > 1e-4:
        raise SystemExit(f"라벨 EPDMS 정의 불일치(최대 {np.abs(chk - tr['epdms']).max():.2e}) — EC 가중 등 확인")
    cm = calib_mask(tr["tokens"])
    trn, cal = sub_idx(tr, ~cm), sub_idx(tr, cm)
    print(f"[데이터] 학습 {(~cm).sum()} 창, 보정 {cm.sum()} 창, {time.time() - t0:.0f}s", flush=True)

    fail, _, reg = S.targets(trn)
    q, t, v, x = S.tensors(trn)
    yf, yr = torch.from_numpy(fail), torch.from_numpy(reg)
    ye = torch.from_numpy(trn["epdms"].astype(np.float32))
    model = S.Selector()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    n = len(q); steps = a.epochs * ((n + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    w = torch.from_numpy(S.W / S.W.sum()).float()
    log = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, a.bs):
            ix = perm[i:i + a.bs]
            fl, rl = model(q[ix], t[ix], v[ix], x[ix])
            l_f = Fn.binary_cross_entropy_with_logits(fl, yf[ix])
            l_r = Fn.binary_cross_entropy_with_logits(rl, yr[ix])
            exp_e = torch.prod(1 - torch.sigmoid(fl), -1) * (torch.sigmoid(rl) @ w)            # (B,16)
            l_l = -(torch.softmax(ye[ix] / a.tau, -1) * torch.log_softmax(exp_e / a.tau, -1)).sum(-1).mean()
            loss = l_f + l_r + 0.5 * l_l
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(ix)
        fl_c, rl_c = S.predict(model, cal)
        e_c = S.expected_epdms(fl_c, rl_c)
        pick = S.choose(e_c, cal["veto"], cal["sel"])
        ar = np.arange(len(pick))
        rec = dict(epoch=ep, loss=tot / n, calib_epdms_sel=float(cal["epdms"][ar, cal["sel"]].mean()),
                   calib_epdms_selector=float(cal["epdms"][ar, pick].mean()), t=round(time.time() - t0))
        log.append(rec); print(rec, flush=True)
    torch.save(dict(state_dict=model.state_dict(), args=vars(a)), os.path.join(a.out, "selector.pt"))

    # 결합 가중 α 는 보정 분할에서만 고른다
    fl_c, rl_c = S.predict(model, cal)
    ar = np.arange(len(cal["sel"]))
    alpha_tab = {}
    for al in ALPHAS:
        pk = S.choose(final_score(fl_c, rl_c, cal["raw"], al), cal["veto"], cal["sel"])
        alpha_tab[str(al)] = float(cal["epdms"][ar, pk].mean())
    alpha = float(max(ALPHAS, key=lambda al: alpha_tab[str(al)]))
    print(f"[보정] α 별 EPDMS {alpha_tab} → α={alpha}", flush=True)
    rep = dict(train=[os.path.abspath(p) for p in a.train], n_train=int((~cm).sum()), n_calib=int(cm.sum()), log=log,
               alpha_calib=alpha_tab, alpha=alpha, calib_sel=float(cal["epdms"][ar, cal["sel"]].mean()))
    json.dump(dict(alpha=alpha), open(os.path.join(a.out, "alpha.json"), "w"))

    if a.heldout:
        ho = C.load_dir(a.heldout)
        if set(ho["tokens"]) & set(tr["tokens"]):
            raise SystemExit("보류 창이 학습 창과 겹친다")
        ar = np.arange(len(ho["sel"]))
        fl_h, rl_h = S.predict(model, ho)
        pk = S.choose(final_score(fl_h, rl_h, ho["raw"], alpha), ho["veto"], ho["sel"])
        e_sel = ho["epdms"][ar, ho["sel"]]; e_new = ho["epdms"][ar, pk]; e_or = ho["epdms"].max(1)
        res = dict(n=int(len(ar)), sel=mean_ci(e_sel), selector=mean_ci(e_new), oracle=float(e_or.mean()),
                   delta_vs_sel=diff_ci(e_new, e_sel), override_rate=float((pk != ho["sel"]).mean()))
        sub = ho["sub"]
        for nm in ("nc", "dac", "ep", "ttc"):
            c = C.HEAD_COL[nm]
            res[f"{nm}_sel"] = float(sub[ar, ho["sel"], c].mean()); res[f"{nm}_selector"] = float(sub[ar, pk, c].mean())
        if a.filter_heads and a.filter_rule:
            ck = torch.load(a.filter_heads, map_location="cpu", weights_only=True)
            fm = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0))); fm.load_state_dict(ck["state_dict"])
            z = C.predict_logits(fm, ho)
            T = np.array([ck["temperatures"][h] for h in C.HEADS]); p = 1 / (1 + np.exp(-z / T))
            rj = json.load(open(a.filter_rule))
            fk = RU.apply(rj["rule"], rj["params"], p, ho["resc"], ho["veto"], ho["sel"], ho["L"])
            e_f = ho["epdms"][ar, fk]
            res["filter"] = mean_ci(e_f); res["delta_vs_filter"] = diff_ci(e_new, e_f)
            for nm in ("nc", "ep"):
                res[f"{nm}_filter"] = float(sub[ar, fk, C.HEAD_COL[nm]].mean())
        rep["heldout"] = res
        print("[보류 1회]", json.dumps(res, ensure_ascii=False), flush=True)
    rep["finished"] = time.strftime("%F %T")
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
