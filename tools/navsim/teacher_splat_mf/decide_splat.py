# 신규(2026-12-01): T3-G 판정 (docs/teacher_linked_splat_meanflow_20261201.md §2.3 — 규칙은 결과 전에 고정).
import json
import os
import sys

import numpy as np

W = "results/teacher_splat_mf_20261201"
TH = ["0.0", "0.005", "0.01", "0.02", "0.03"]


def main():
    g = {}
    for sub in ("tune_a", "tune_b"):
        g.update(json.load(open(os.path.join(W, sub, "grid.json"))))
    ab = lambda v, th: np.array([g[f"{v}|{th}"][f"s{s}"]["abs"] for s in range(3)])
    ref = ab("ref", "0.01")
    assert abs(ref.mean() - 93.424) <= 0.002, f"기준 재현 실패 {ref}"
    th = max(TH, key=lambda t: ab("pal_sp", t).mean())
    sp = ab("pal_sp", th)
    comp = {"A_vs_ref0.01": (ref, 0.30), "B_vs_pcm_ag_lang": (ab("pcm_ag_lang", th), 0.15),
            "C_vs_spS_shuffled": (ab("pal_spS", th), 0.15), "D_vs_spU_student_only": (ab("pal_spU", th), 0.15)}
    res = dict(theta=th, pal_sp=sp.tolist(), pal_sp_mean=float(sp.mean()), ref=ref.tolist(), tests={})
    ok = True
    for k, (b, m) in comp.items():
        dlt = sp - b
        p = bool(dlt.mean() >= m and (dlt > 0).all())
        ok &= p
        res["tests"][k] = dict(base=b.tolist(), delta=dlt.tolist(), mean=float(dlt.mean()), margin=m, pass_=p)
        print(f"{k}: Δ {dlt.mean():+.3f} ({', '.join(f'{x:+.3f}' for x in dlt)}) 기준 {m} → {'통과' if p else '불통과'}")
    res["table"] = {f"{v}|{t}": float(ab(v, t).mean()) for v in ("ref", "pcm_ag_lang", "pal_sp", "pal_spS", "pal_spU") for t in TH}
    res["pass_T3_G"] = bool(ok)
    print(f"θ* {th} pal_sp {sp.mean():.3f} → {'PASS' if ok else 'FAIL'}")
    json.dump(res, open(os.path.join(W, "t3_decision.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
