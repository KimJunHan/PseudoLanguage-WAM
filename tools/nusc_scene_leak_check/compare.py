# 수정(2026-12-03): 새 파일 — probe.py 출력(seq/seq2/fresh/reset .npz) 표본별 비교.
#   계획: plan_temp_2hz 최대 절대 차(m), 3 s 끝점 거리. 검출: 점수 내림차순 상위 점수 차, 점수 0.3 이상 상자의 가장 가까운 상대 상자 중심 거리.
#   지도: 점수 내림차순 차. 장면 안 프레임 번호(0 = 장면 첫 표본)별로 모은다.
import json
import sys

import numpy as np


def load(d, m):
    z = np.load(f"{d}/{m}.npz")
    return {k: z[k] for k in z.files}


def det_dist(a_box, a_s, b_box, b_s, thr=0.3):
    ka = a_s >= thr
    if ka.sum() == 0:
        return 0.0
    ca, cb = a_box[ka, :3], b_box[b_s >= 0.1, :3]
    if len(cb) == 0:
        return float("inf")
    d = np.linalg.norm(ca[:, None] - cb[None], axis=-1).min(1)
    return float(d.max())


def cmp(A, B, scenes):
    rows = []
    off = 0
    for si, (s0, n) in enumerate(scenes):
        for f in range(n):
            j = off + f
            dp = np.abs(A["plan"][j] - B["plan"][j]).max()
            de = np.linalg.norm(A["plan"][j][-1] - B["plan"][j][-1])
            sa, sb = np.sort(A["score"][j])[::-1], np.sort(B["score"][j])[::-1]
            ds = np.abs(sa[:50] - sb[:50]).max()
            dd = max(det_dist(A["box"][j], A["score"][j], B["box"][j], B["score"][j]),
                     det_dist(B["box"][j], B["score"][j], A["box"][j], A["score"][j]))
            dm = np.abs(np.sort(A["map_score"][j])[::-1] - np.sort(B["map_score"][j])[::-1]).max()
            rows.append(dict(scene=si, frame=f, idx=s0 + f, plan_max=float(dp), plan_end=float(de), det_score=float(ds),
                             det_center=dd, map_score=float(dm)))
        off += n
    return rows


def summ(rows, name):
    print(f"== {name}")
    by = {}
    for r in rows:
        by.setdefault(r["scene"], []).append(r)
    for s, rr in by.items():
        nz = [r["frame"] for r in rr if r["plan_max"] > 1e-6 or r["det_score"] > 1e-6 or r["map_score"] > 1e-6]
        last = max(nz) if nz else None
        print(f" scene{s} f0 plan_max {rr[0]['plan_max']:.3f} end {rr[0]['plan_end']:.3f} det_score {rr[0]['det_score']:.3f} "
              f"det_center {rr[0]['det_center']:.2f} map {rr[0]['map_score']:.3f} | frames differing {len(nz)}/{len(rr)} last {last} | "
              f"plan_max per frame 0..7 " + " ".join(f"{r['plan_max']:.2f}" for r in rr[:8]) +
              f" | max over f>=8 {max(r['plan_max'] for r in rr[8:]):.3f}")


def main():
    d = sys.argv[1]
    meta = json.load(open(f"{d}/meta.json"))
    scenes = meta["scenes"]
    R = {m: load(d, m) for m in ("seq", "seq2", "fresh", "reset")}
    out = {}
    for a, b in (("seq", "seq2"), ("fresh", "reset"), ("seq", "fresh")):
        rows = cmp(R[a], R[b], scenes)
        summ(rows, f"{a} vs {b}")
        out[f"{a}_vs_{b}"] = rows
    print("gaps", meta["gap_from_prev_s"], "seq vs results.pkl", meta["seq_vs_resultspkl_plan_maxdiff"])
    json.dump(out, open(f"{d}/compare.json", "w"))


if __name__ == "__main__":
    main()
