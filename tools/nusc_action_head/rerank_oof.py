# 신규(2026-12-02): v2 앵커 — 배포 계획(교사 재선택 머리 G, 12-02 PASS)의 모드별 점수를 train 은 장면 2 겹 OOF 로, val 은 기존 final 예측으로.
"""재선택 머리 자체(구조·고른 lr/ep/μ = choice_s{s}_G.json)는 바꾸지 않는다. train 행은 fold_of(scene) 2 겹: 다른 겹으로 학습 → 이 겹 예측
(행동 머리 선택과 같은 겹 → 행동 머리의 OOF 선택에서 앵커가 자기 표본 라벨을 본 적이 없다). val 은 final_s{s}_G.npz(이미 판정에 쓰인 배포 출력) 그대로.
산출 results/nusc_action_head_v2_20261202/rr_s{s}.npz : score_train (n_train,16), score_val (n_val,16), 점수 = l2hat + μ·pcol (작을수록 선택).
사용: CUDA_VISIBLE_DEVICES=3 python tools/nusc_action_head/rerank_oof.py <seed>"""
import importlib.util, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sp = importlib.util.spec_from_file_location("rr_head", os.path.join(ROOT, "tools/nusc_teacher_rerank/head.py"))
RH = importlib.util.module_from_spec(sp); sp.loader.exec_module(RH)
OUT = os.path.join(ROOT, "results/nusc_action_head_v2_20261202")

def main(seed):
    op = os.path.join(OUT, f"rr_s{seed}.npz")
    if os.path.exists(op):
        raise SystemExit(f"{op} 있음")
    ch = json.load(open(os.path.join(RH.W, f"choice_s{seed}_G.json")))["choice"]
    z = RH.load(seed, "train"); T = RH.load_T()
    fold = np.array([RH.fold_of(c) for c in z["scene"]]); ev = z["ev"]
    n = len(z["tokens"]); sc = np.full((n, 16), np.nan)
    for k in range(2):
        tr = np.where(ev & (fold != k))[0]; te = np.where(fold == k)[0]
        x0 = z["X0"].astype(np.float32); st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        dk = RH.Data(z, "G", T, stats=st)
        out, _ = RH.train_eval("G", dk, tr, [(dk, te)], ch["lr"], [ch["ep"]])
        lh, pc = out[ch["ep"]][0]; sc[te] = lh + ch["mu"] * pc
    if not np.isfinite(sc).all():
        raise RuntimeError("OOF 점수 비유한/누락")
    f = np.load(os.path.join(RH.W, f"final_s{seed}_G.npz"))
    zv = RH.load(seed, "val"); assert np.array_equal(f["tokens"], zv["tokens"])
    sv = f["l2hat"] + float(f["mu"]) * f["pcol"]
    np.savez(op, score_train=sc.astype(np.float32), score_val=sv.astype(np.float32), tokens_train=z["tokens"], tokens_val=zv["tokens"],
             choice=json.dumps(ch))
    print(f"[rr oof s{seed}] {ch} train OOF 선택 = 배포 선택 비율 {(sc.argmin(1) == z['sel_dep']).mean():.3f}", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]))
