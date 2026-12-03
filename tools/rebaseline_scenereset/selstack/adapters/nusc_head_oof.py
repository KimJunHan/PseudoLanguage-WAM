# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 nuScenes 어댑터 — 교사 재선택 머리(G, 통과본 v1)의 train 교차 적합(OOF) 출력.
"""선택 스택은 nuScenes 에서 '교사 재선택 머리의 선택' 위에 얹는다(상류 선택 sel = argmin(l2hat + μ·pcol)).
train 에서 스택을 학습·선택하려면 머리 출력이 train 표본마다 '그 표본을 보지 않은' 값이어야 한다 → 머리 select 와 같은 장면 2 겹
(probe_hidden_nusc.fold_of)으로, 이미 고른 (lr, ep)(choice_s{s}_G.json, val 미사용)로 학습 겹(평가 표본 ev)만 학습하고
다른 겹의 모든 표본(ev 아닌 표본 포함 — 사슬 직전 선택에 필요)을 예측한다. 머리 코드·하이퍼파라미터는 tools/nusc_teacher_rerank/head.py 그대로.
val 은 읽지 않는다. 산출 results/rebaseline_scenereset_20261203/selstack/nusc/head_oof_s{s}.npz (l2hat, pcol, mu, tokens).
사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=. python tools/selstack/adapters/nusc_head_oof.py --seed s
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_teacher_rerank"))
import head as H  # noqa: E402

OUT = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    _cv = os.environ.get("CUDA_VISIBLE_DEVICES", "")   # 수정(2026-12-03): 재기준 사본 — GPU1 금지, GPU0 은 HIPAD_ALLOW_GPU0=1(종전 GPU0 고정)
    if not _cv.isdigit() or _cv == "1" or (_cv == "0" and os.environ.get("HIPAD_ALLOW_GPU0") != "1"):
        raise SystemExit("단일 GPU, GPU1 금지, GPU0 은 HIPAD_ALLOW_GPU0=1")
    if os.path.realpath(H.W) != os.path.realpath(os.path.join(ROOT, "results/rebaseline_scenereset_20261203/rerank")):
        raise SystemExit("RERANK_W 가 재기준 폴더가 아니다")
    os.makedirs(OUT, exist_ok=True)
    out_p = os.path.join(OUT, f"head_oof_s{a.seed}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음")
    t0 = time.time()
    ch = json.load(open(os.path.join(H.W, f"choice_s{a.seed}_G.json")))["choice"]
    z = H.load(a.seed, "train"); T = H.load_T()
    n = len(z["tokens"]); ev = z["ev"]
    fold = np.array([H.fold_of(c) for c in z["scene"]])
    LH = np.full((n, 16), np.nan, np.float32); PC = np.full((n, 16), np.nan, np.float32)
    x0 = z["X0"].astype(np.float32)
    for k in range(2):
        tr = np.where(ev & (fold != k))[0]; te = np.where(fold == k)[0]
        st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)   # select 와 같은 학습 겹 통계
        dk = H.Data(z, "G", T, stats=st)
        out, _ = H.train_eval("G", dk, tr, [(dk, te)], ch["lr"], [ch["ep"]])
        LH[te], PC[te] = out[ch["ep"]][0]
    if not (np.isfinite(LH).all() and np.isfinite(PC).all()):
        raise RuntimeError("OOF 출력에 빈 표본")
    sel = (LH + ch["mu"] * PC).argmin(1)
    l2, col = H.metrics(z["L2"][ev], z["COL"][ev], sel[ev])
    np.savez(out_p, l2hat=LH, pcol=PC, mu=ch["mu"], lr=ch["lr"], ep=ch["ep"], tokens=z["tokens"], fold=fold)
    rep = dict(seed=a.seed, choice=ch, oof_train_L2=l2, oof_train_col=col, select_oof_L2=ch["L2"], select_oof_col=ch["col"], sec=time.time() - t0)
    json.dump(rep, open(out_p.replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
