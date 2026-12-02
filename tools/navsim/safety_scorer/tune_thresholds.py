# 수정(2026-11-17): heads_v2 — 안전 판정 문턱을 학습 창의 보정 분할(10 %)에서만 고른다. 신규 파일(기존 소스 무수정). 보류 5,000 창은 읽지 않는다.
"""heads_v1 의 헤드(보정 분할 밖 90 % 로 학습)를 그대로 쓰고, 문턱만 보정 분할(train_heads.calib_mask = sha256(token) % 10 == 0)에서
eval_heldout 과 같은 선택 규칙의 필터 EPDMS 최대로 고른다.
규칙(실행 전 고정):
  ① 공유 문턱 t ∈ {0.02, 0.03, …, 0.50}(49 개) — 세 헤드 같은 t.
  ② 헤드별 문턱 (t_nc, t_dac, t_ttc) ∈ {0.02, 0.04, …, 0.50}³(13³ = 2,197 개).
  최종 = ② 의 최선이 ① 의 최선보다 보정 분할 EPDMS 로 0.10 점 넘게 높을 때만 ②, 아니면 ①(문턱 3 개를 3,000 창에서 고르는 과적합 방지).
  동점은 더 큰 문턱(덜 덮어씀) 쪽. 보정 분할은 온도 보정에도 쓰였다(그 온도 그대로; 헤드 가중치에는 쓰이지 않음).
산출: <out>/thresholds.json(thresholds, 선택 근거, 보정 분할 곡선) — eval_heldout.py --thresholds-json 입력.
사용: python tools/navsim/safety_scorer/tune_thresholds.py --heads <v1>/heads.pt --out <v2 폴더>
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from train_heads import calib_mask  # noqa: E402

PER_HEAD_MARGIN = 0.10


def filtered_epdms(p, th, resc, veto, sel, E):
    """eval_heldout.select 와 같은 규칙(벡터화). → 장면 평균 EPDMS(×100), 덮어쓰기 비율."""
    unsafe = (p >= th).any(-1)
    ar = np.arange(len(sel))
    flag = unsafe[ar, sel]
    S = ~veto & ~unsafe
    alt = np.where(S, resc, -np.inf).argmax(1)
    new = np.where(flag & S.any(1), alt, sel)
    return float(E[ar, new].mean() * 100), float((new != sel).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout-tokens", default="results/navsim_headroom_20261116/tokens_5000.npz")
    a = ap.parse_args()
    torch.set_num_threads(12)
    ck = torch.load(a.heads, map_location="cpu", weights_only=True)
    d = C.concat([C.load_dir(p) for p in ck["train_dirs"]])
    cm = calib_mask(d["tokens"])
    ca = {k: v[cm] for k, v in d.items()}
    ho = set(np.load(a.heldout_tokens)["tokens"].astype(str))
    if ho & set(ca["tokens"]):
        raise SystemExit("보정 분할에 보류 token — 중단")
    model = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0)))
    model.load_state_dict(ck["state_dict"])
    z = C.predict_logits(model, ca)
    T = np.array([ck["temperatures"][h] for h in C.HEADS])
    p = 1 / (1 + np.exp(-z / T))
    E, resc, veto, sel = ca["epdms"], ca["resc"], ca["veto"], ca["sel"]
    base = float(E[np.arange(len(sel)), sel].mean() * 100)
    shared = [round(x, 2) for x in np.arange(0.02, 0.5001, 0.01)]
    curve = []
    for t in shared:
        e, o = filtered_epdms(p, np.full(3, t), resc, veto, sel, E)
        curve.append(dict(t=t, epdms=e, override=o))
    best_s = max(curve, key=lambda r: (round(r["epdms"], 9), r["t"]))
    grid = [round(x, 2) for x in np.arange(0.02, 0.5001, 0.04)]
    best_h = None
    for th in itertools.product(grid, repeat=3):
        e, o = filtered_epdms(p, np.array(th), resc, veto, sel, E)
        key = (round(e, 9), sum(th))
        if best_h is None or key > best_h[0]:
            best_h = (key, dict(t=list(th), epdms=e, override=o))
    best_h = best_h[1]
    use_per_head = best_h["epdms"] > best_s["epdms"] + PER_HEAD_MARGIN
    th = best_h["t"] if use_per_head else [best_s["t"]] * 3
    res = dict(thresholds=dict(zip(C.HEADS, th)), choice="per_head" if use_per_head else "shared",
               calib=dict(n_windows=int(cm.sum()), selected_epdms=base, best_shared=best_s, best_per_head=best_h,
                          default_0p5=next(r for r in curve if abs(r["t"] - 0.5) < 1e-9)),
               rule=f"공유 0.02–0.50(0.01 간격) vs 헤드별 0.02–0.50(0.04 간격)³; 헤드별은 +{PER_HEAD_MARGIN} 점 넘게 나을 때만; 동점 → 큰 문턱",
               shared_curve=curve, heads_ckpt=os.path.abspath(a.heads), temperatures=ck["temperatures"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "thresholds.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("thresholds", "choice", "calib")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
