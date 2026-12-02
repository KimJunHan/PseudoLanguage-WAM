# 신규(2026-12-02): GGS-R Gaussian 장 준비(CPU) — 설계 docs/ggs_r_nusc_20261202.md §2.
#   교사 장(split 별, 시드 무관) + 섞기 공여 색인 + 학생 장(진단군, 시드·split 별). 표본 순서 = 재선택 기록 prep_s{s}_{split}.npz.
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/nusc_ggs_rerank/prep_field.py [--student]
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf"))
from tools.nusc_ggs_rerank.ggs_field import save_field, student_field, teacher_field  # noqa: E402
from probe_hidden_nusc import shuffle_rows  # noqa: E402

RW = "results/nusc_teacher_rerank_20261201"
OUT = "results/ggs_r_nusc_20261202/field"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--student", action="store_true"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for sp in ("train", "val"):
        z0 = np.load(os.path.join(RW, f"prep_s0_{sp}.npz"))
        toks, scene = z0["tokens"], z0["scene"]
        for s in (1, 2):
            zs = np.load(os.path.join(RW, f"prep_s{s}_{sp}.npz"))
            if not ((zs["tokens"] == toks).all() and (zs["scene"] == scene).all()):
                raise RuntimeError(f"시드 {s} {sp} 표본 순서가 s0 과 다르다")
        p = os.path.join(OUT, f"teacher_{sp}.npz")
        if not os.path.exists(p):
            t0 = time.time(); f = teacher_field(list(toks))
            save_field(p, f, tokens=toks)
            print(f"[교사 장 {sp}] n {len(toks)} 유효 물체 {f['valid'][:, :].sum(1).mean():.2f}/표본, {time.time() - t0:.0f}s", flush=True)
        donor = shuffle_rows(scene, np.arange(len(scene)), seed=0)       # 재선택 머리 S 군과 같은 규칙·시드(장면 단위 Sattolo)
        if (scene[donor] == scene).any():
            raise RuntimeError("섞기 공여가 같은 장면")
        np.save(os.path.join(OUT, f"donor_{sp}.npy"), donor)
        if a.student:
            import torch
            for s in range(3):
                p = os.path.join(OUT, f"student_s{s}_{sp}.npz")
                if os.path.exists(p):
                    continue
                t0 = time.time()
                d = torch.load(os.path.join(RW, f"dump_s{s}_{sp}", "dump.pt"), map_location="cpu", weights_only=False)
                S = d["samples"]
                if [x["token"] for x in S] != list(toks):
                    raise RuntimeError(f"학생 기록 s{s} {sp} 순서 불일치")
                f = student_field(S); del d, S
                save_field(p, f, tokens=toks)
                print(f"[학생 장 s{s} {sp}] 유효 {f['valid'].sum(1).mean():.2f}/표본, {time.time() - t0:.0f}s", flush=True)
    print("FIELD_DONE", flush=True)


if __name__ == "__main__":
    main()
