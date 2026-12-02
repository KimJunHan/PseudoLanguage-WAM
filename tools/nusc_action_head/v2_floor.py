# 신규(2026-12-02): v2 표현의 정답 토큰 바닥(train 만, 모델 없음) — 설계 선택 근거. coll_floor_analysis 의 충돌 작업 재사용.
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from common import SPECS, Codebook, cum_avg  # noqa
import coll_floor_analysis as CF  # noqa
import v2  # noqa
from multiprocessing import get_context

def main():
    import torch
    z = np.load(os.path.join(ROOT, "results/nusc_action_head_20261202/act_s0_train.npz"))
    ev = z["ev"]; toks = z["tokens"][ev]; gt = z["gt"][ev].astype(np.float64); gtok = z["gt_tok"][ev]
    cb = Codebook(SPECS["nusc"]["codebook"], SPECS["nusc"]["K"])
    rho = v2.rho_target(cb.book, gtok, gt)
    V = {"v1_greedy": cb.decode_batch(gtok), "fs_only": v2.decode_v2(cb.book, gtok),
         "v2_fs+rho(±0.1, 정지 0)": v2.decode_v2(cb.book, gtok, rho)}
    for sc in (0.5, 0.0):   # 보정 축소(모델이 보정을 덜 맞힐 때의 감도)
        V[f"v2_fs+{sc}·rho"] = v2.decode_v2(cb.book, gtok, sc * rho)
    names = list(V)
    d = torch.load(os.path.join(ROOT, "results/nusc_teacher_rerank_20261201/dump_s0_train/dump.pt"), map_location="cpu", weights_only=False)
    fut = {s["token"]: s["fut"] for s in d["samples"]}; del d
    with get_context("fork").Pool(16) as pool:
        R = pool.map(CF._floor_job, [(gt[i], [V[k][i] for k in names], fut[t]) for i, t in enumerate(toks)], chunksize=32)
    C = np.stack([r[0] for r in R])
    out = dict(split="train", n=int(ev.sum()), note="정답 토큰 바닥(모델 없음), train 만", options={},
               rho_abs_pct={q: float(np.percentile(np.abs(rho), q)) for q in (50, 90, 99)}, rho_clip_frac=float((np.abs(rho) >= v2.RHO_MAX - 1e-9).mean()))
    for j, k in enumerate(names):
        out["options"][k] = dict(L2=[round(v, 5) for v in cum_avg(np.linalg.norm(V[k] - gt, axis=-1).mean(0), (2, 4, 6))], col_pct=CF.rate(C[:, j].astype(bool)))
    json.dump(out, open(os.path.join(ROOT, "results/nusc_action_head_v2_20261202/v2_floor_train.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
