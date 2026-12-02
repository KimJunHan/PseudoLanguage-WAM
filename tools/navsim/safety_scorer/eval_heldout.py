# 수정(2026-11-17): 안전 판정 채점기 보류 집합 평가 — 신규 파일(기존 소스 무수정). docs/navsim_subscore_scorer_20261116.md §2.4 규칙.
"""보류 5,000 창(navtrain, 학습에 안 씀)에 선택 규칙을 적용하고 채점된 라벨로 평가한다. CPU.
규칙(사전 고정, 문턱 t = 0.5, 온도 보정 확률):
  unsafe(m) = 어떤 헤드든 p̂_fail(m) ≥ t.  top = 현재 선택(rescore 후 argmax).
  unsafe(top) 가 아니면 그대로. unsafe(top) 이면 S = {m : −999 거부 아님 ∧ unsafe 아님}; S 가 비지 않으면 S 안의 rescore 점수 argmax, 비면 그대로.
보고: 헤드별 AUC(모든 모드 / 거부 아닌 모드), 덮어쓰기 비율, EPDMS 선택 vs 필터(쌍 부트스트랩 CI), 하위 점수 둘 다, 같은 규칙의 완벽한 라벨 상한,
  관문(EPDMS 차 ≥ +1.0 ∧ NC 차 ≥ 0 ∧ EP 차 ≥ −0.5; 점 추정 기준, CI 도 함께 적음).
사용: python tools/navsim/safety_scorer/eval_heldout.py --heads <dir>/heads.pt --heldout <dir> --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import rules as RU  # noqa: E402  # 수정(2026-11-17): heads_v3 — rule_search 가 고른 규칙(A/B/T)을 그대로 적용

SUB = ["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc"]


def select(resc, veto, unsafe, sel):
    n = len(sel)
    ar = np.arange(n)
    new = sel.copy()
    flag = unsafe[ar, sel]
    S = ~veto & ~unsafe
    for i in np.where(flag)[0]:
        if S[i].any():
            new[i] = int(np.argmax(np.where(S[i], resc[i], -np.inf)))
    return new, flag


def paired_boot(a, b, n=2000, seed=0):
    r = np.random.default_rng(seed)
    d = b - a
    m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summary(d, pick):
    ar = np.arange(len(pick))
    return dict(epdms=float(d["epdms"][ar, pick].mean() * 100),
                **{k: float(d["sub"][ar, pick, j].mean() * 100) for j, k in enumerate(SUB)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--heldout-tokens", default="results/navsim_headroom_20261116/tokens_5000.npz")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--thresholds-json", default=None, help="수정(2026-11-17): heads_v2 — 헤드별 문턱 json({'thresholds': {nc, dac, ttc}}, 보정 분할에서 고른 값). 주면 --threshold 대신 쓴다")
    ap.add_argument("--rule-json", default=None, help="수정(2026-11-17): heads_v3 — {'rule': 'A', 'params': {...}} (rule_search chosen). 주면 문턱 규칙 대신")
    ap.add_argument("--gate", choices=["v1", "safe"], default="v1",
                    help="v1 = ΔEPDMS ≥ 1.0 ∧ NC 안 낮음 ∧ EP 하락 ≤ 0.5; safe(사전 등록 11-17) = CI 하한 > 0 ∧ ΔEPDMS ≥ 0.5 ∧ NC 안 낮음 ∧ EP 하락 ≤ 0.5 ∧ 덮어쓰기 ≤ 10 %")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="코드 경로 스모크(보류 token 목록 일치 검사 생략)")
    a = ap.parse_args()
    torch.set_num_threads(8)
    ck = torch.load(a.heads, map_location="cpu", weights_only=True)
    if list(ck["heads"]) != list(C.HEADS):
        raise SystemExit(f"헤드 {ck['heads']} ≠ {C.HEADS}")
    d = C.load_dir(a.heldout)
    if not a.smoke:
        ho = np.load(a.heldout_tokens)["tokens"].astype(str)
        if set(ho) != set(d["tokens"]):
            raise SystemExit("보류 폴더 token 이 tokens_5000 과 다르다")
        if set(d["tokens"]) & set(t for p in ck["train_dirs"] for t in np.load(os.path.join(p, "modes.npz"))["tokens"].astype(str)):
            raise SystemExit("보류 token 이 학습 폴더에 있다")
    model = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0)))
    model.load_state_dict(ck["state_dict"])
    z = C.predict_logits(model, d)
    T = np.array([ck["temperatures"][h] for h in C.HEADS])
    p = 1 / (1 + np.exp(-z / T))                                  # (n,16,H) 실패 확률
    y = C.labels(d)
    if a.thresholds_json:
        tj = json.load(open(a.thresholds_json))["thresholds"]
        th = np.array([float(tj[h]) for h in C.HEADS])
    else:
        th = np.full(len(C.HEADS), a.threshold)
    unsafe = (p >= th).any(-1)
    sel = d["sel"]
    new, flag = select(d["resc"], d["veto"], unsafe, sel)
    perf_unsafe = y.any(-1).astype(bool)                          # 같은 규칙, 완벽한 라벨(상한)
    perf, _ = select(d["resc"], d["veto"], perf_unsafe, sel)
    rule_info = None
    if a.rule_json:
        rj = json.load(open(a.rule_json))
        rule_info = dict(rule=rj["rule"], params=rj["params"])
        new = RU.apply(rj["rule"], rj["params"], p, d["resc"], d["veto"], sel, d["L"])
        if rj["rule"] in ("A", "B"):
            flag = RU.risk(p)[np.arange(len(sel)), sel] >= rj["params"]["tau"]
        perf = RU.apply(rj["rule"], rj["params"], y.astype(np.float64), d["resc"], d["veto"], sel, d["L"])
    ar = np.arange(len(sel))
    e0, e1 = d["epdms"][ar, sel], d["epdms"][ar, new]
    s0, s1, sp = summary(d, sel), summary(d, new), summary(d, perf)
    nv = ~d["veto"]
    heads = {}
    for h, name in enumerate(C.HEADS):
        heads[name] = dict(auc_all_modes=C.auc(y[..., h], p[..., h]), auc_nonvetoed=C.auc(y[..., h][nv], p[..., h][nv]),
                           auc_selected_mode=C.auc(y[ar, sel, h], p[ar, sel, h]),
                           pos_rate=float(y[..., h].mean()), pred_fail_rate=float((p[..., h] >= th[h]).mean()),
                           selected_fail_rate=float(y[ar, sel, h].mean()),
                           selected_fail_recall=float(((p[ar, sel, h] >= th[h]) & (y[ar, sel, h] > 0)).sum() /
                                                      max(1, (y[ar, sel, h] > 0).sum())),
                           selected_flag_precision=float(((p[ar, sel, h] >= th[h]) & (y[ar, sel, h] > 0)).sum() /
                                                         max(1, (p[ar, sel, h] >= th[h]).sum())))
    changed = new != sel
    delta = {k: s1[k] - s0[k] for k in s0}
    ci = [c * 100 for c in paired_boot(e0, e1)]
    if a.gate == "v1":
        gate = dict(epdms_ge_1=delta["epdms"] >= 1.0, nc_not_lower=delta["nc"] >= 0.0, ep_not_more_than_0p5_lower=delta["ep"] >= -0.5)
    else:
        gate = dict(ci_lower_gt_0=ci[0] > 0, epdms_ge_0p5=delta["epdms"] >= 0.5, nc_not_lower=delta["nc"] >= 0.0,
                    ep_not_more_than_0p5_lower=delta["ep"] >= -0.5, override_le_10pct=float(changed.mean()) <= 0.10)
    gate["pass"] = all(gate.values())
    res = dict(n=int(len(sel)), thresholds=dict(zip(C.HEADS, th.tolist())), thresholds_json=a.thresholds_json, temperatures=ck["temperatures"], heads=heads,
               top_flagged_rate=float(flag.mean()), override_rate=float(changed.mean()),
               flagged_but_no_safe_alt=float((flag & ~changed).mean()),
               selected=s0, filtered=s1, delta=delta, delta_epdms_ci=ci, rule=rule_info, gate_kind=a.gate,
               selected_any_fail_recall=float((flag & y[np.arange(len(sel)), sel].any(-1)).sum() / max(1, y[np.arange(len(sel)), sel].any(-1).sum())),
               perfect_label_same_rule=sp,
               overrides=dict(helped=float((e1 > e0 + 1e-9).mean()), hurt=float((e1 < e0 - 1e-9).mean()),
                              neutral_changed=float((changed & np.isclose(e1, e0)).mean())),
               gate=gate, heads_ckpt=os.path.abspath(a.heads), heldout=os.path.abspath(a.heldout))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o)))


if __name__ == "__main__":
    main()
