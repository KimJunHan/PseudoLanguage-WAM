# 수정(2026-12-01): 교사 재생성 v3 — 칸 수(K, M)·먼 거리 띠 근거 통계. TRAIN 만(val 미사용), CPU 8 프로세스 이하.
"""출력 results/teacher_regen_v3_20261201/explore_train.json

1) 후보 GT(v2 필터) 수·거리 구간별 수, Q1 칸 수 K 별 '후보 중 칸 안에 들어가는 비율'(라벨 상한 재현율) — 구간별.
2) 먼 후보(20–55 m) 수, Q2 칸 수 M 별 포함 비율.
3) 카메라별 띠 행 범위·띠 축척(원본 대비)·영상 토큰 수, v2 전체 영상 축척.
4) 먼 후보가 띠 안에 들어가는 비율(투영 상자 높이의 ≥ 50 % 가 띠 안) — 라벨 쪽 검사(추론에 GT 안 씀),
   투영 높이(px) 분포: v2 입력 축척 vs 띠 축척, 11-25 진단의 높이 구간(8–16/16–32/32–64/≥64 px).
5) gt_boxes z 규약 확인(박스 중심 z 분포).
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import common_v3 as C3  # noqa: E402
import crop_v3 as CR  # noqa: E402
import common_v2 as V  # noqa: E402
from gen_teacher_gt import load_infos, pose_speeds  # noqa: E402

BINS = ((0, 10), (10, 20), (20, 30), (30, 55))
KS = (8, 12, 16, 24, 32)
MS = (8, 12, 16, 24)
NTILES = (1, 2, 3)
HBINS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, 1e9))
_INF, _PS = None, None


def _bin(d):
    for a, b in BINS:
        if a <= d < b or (b == 55 and d <= 55):
            return f"{a}-{b}"
    return None


def one(i):
    info = _INF[i]
    es = np.asarray(info["ego_status"], np.float64)
    v0 = V.ego_speed_from_status(es) if V.can_available(es) else _PS[info["token"]][0]
    rows, _ = C3.ranked_candidates(info, v0)
    out = dict(n=len(rows), bins=collections.Counter(), inK={k: collections.Counter() for k in KS},
               nfar=0, inM={m: collections.Counter() for m in MS}, band=[], cover=collections.Counter(),
               hbase=collections.Counter(), hcrop=collections.Counter(), zc=[],
               htile={nt: collections.Counter() for nt in NTILES})
    for r_i, r in enumerate(rows):
        b = _bin(r["dist"]); out["bins"][b] += 1
        for k in KS:
            out["inK"][k][b] += int(r_i < k)
    far_idx = [r_i for r_i, r in enumerate(rows) if r["dist"] > C3.FAR_MIN]
    out["nfar"] = len(far_idx)
    for rank, r_i in enumerate(far_idx):
        for m in MS:
            out["inM"][m][_bin(rows[r_i]["dist"])] += int(rank < m)
    bands = CR.sample_bands(info)
    sb, _ = CR.base_scale()
    for (top, bot) in bands:
        s, ntok = CR.effective_scale(top, bot)
        out["band"].append((top, bot, s, ntok))
        for nt in NTILES:
            tw = CR.tile_cols(nt)[0]
            out.setdefault("tile_scale", {}).setdefault(nt, []).append(CR.effective_scale(top, bot, tw[1] - tw[0]))
    boxes = np.asarray(info["gt_boxes"], np.float64)
    for r_i in far_idx:
        b = boxes[rows[r_i]["box_index"]]
        out["zc"].append(float(b[2]))
        cor = CR.box_corners_lidar(b)
        best = None
        for ci, c in enumerate(CR.QWEN_CAMS):
            p = CR.project_box(info["cams"][c], cor)
            if p is None:
                continue
            u0, v0_, u1, v1, _ = p
            uc = 0.5 * (u0 + u1)
            if not (0 <= uc < CR.IMG_W):
                continue
            vt, vb = max(v0_, 0), min(v1, CR.IMG_H)
            if vb <= vt:
                continue
            top, bot, s, _ = out["band"][ci]
            ov = max(0.0, min(vb, bot) - max(vt, top)) / (vb - vt)
            cand = (ov, ci, vb - vt, s)
            if best is None or cand[0] > best[0]:
                best = cand
        key = _bin(rows[r_i]["dist"])
        if best is None:
            out["cover"][f"{key}|noproj"] += 1
            continue
        ov, ci, hpx, s = best
        out["cover"][f"{key}|{'in' if ov >= 0.5 else 'out'}"] += 1
        for a, bb in HBINS:
            if a <= hpx * sb < bb:
                out["hbase"][f"{a}-{bb:g}"] += 1
            if a <= hpx * s < bb:
                out["hcrop"][f"{a}-{bb:g}"] += 1
            for nt in NTILES:
                if a <= hpx * out["tile_scale"][nt][ci][0] < bb:
                    out["htile"][nt][f"{a}-{bb:g}"] += 1
    return out


def main():
    global _INF, _PS
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=4, help="train 표본 간격(전수 = 1)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="results/teacher_regen_v3_20261201/explore_train.json")
    a = ap.parse_args()
    t0 = time.time()
    _INF = load_infos("train")                     # TRAIN 전용(val 미사용)
    _PS = pose_speeds(_INF)
    idx = list(range(0, len(_INF), a.every))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(a.procs, 8)) as pool:
        res = pool.map(one, idx, chunksize=32)
    n_s = len(res)
    bins = collections.Counter(); inK = {k: collections.Counter() for k in KS}; inM = {m: collections.Counter() for m in MS}
    cover = collections.Counter(); hb = collections.Counter(); hc = collections.Counter()
    ns, nfar, bands, zc = [], [], [[] for _ in range(6)], []
    htile = {nt: collections.Counter() for nt in NTILES}; tsc = {nt: [] for nt in NTILES}
    for r in res:
        ns.append(r["n"]); nfar.append(r["nfar"]); bins.update(r["bins"]); cover.update(r["cover"])
        hb.update(r["hbase"]); hc.update(r["hcrop"]); zc += r["zc"]
        for nt in NTILES:
            htile[nt].update(r["htile"][nt]); tsc[nt] += r["tile_scale"][nt]
        for k in KS:
            inK[k].update(r["inK"][k])
        for m in MS:
            inM[m].update(r["inM"][m])
        for ci, bd in enumerate(r["band"]):
            bands[ci].append(bd)
    pct = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95, 99)}  # noqa: E731
    sb, ntb = CR.base_scale()
    farbins = [f"{a}-{b}" for a, b in BINS if a >= 20]
    out = dict(
        created="2026-12-01", split="train(만, val 미사용)", every=a.every, n_samples=n_s,
        candidates_per_sample=dict(mean=float(np.mean(ns)), **pct(ns)), candidates_by_range=dict(bins),
        label_coverage_by_K={k: {b: round(inK[k][b] / max(bins[b], 1), 4) for b in bins} |
                             dict(all=round(sum(inK[k].values()) / sum(bins.values()), 4),
                                  samples_truncated=None) for k in KS},
        samples_with_more_than_K={k: round(float(np.mean(np.asarray(ns) > k)), 4) for k in KS},
        far_per_sample=dict(mean=float(np.mean(nfar)), **pct(nfar)),
        far_coverage_by_M={m: {b: round(inM[m][b] / max(bins[b], 1), 4) for b in farbins} |
                           dict(all=round(sum(inM[m].values()) / max(sum(bins[b] for b in farbins), 1), 4)) for m in MS},
        samples_with_more_far_than_M={m: round(float(np.mean(np.asarray(nfar) > m)), 4) for m in MS},
        base_scale=sb, base_tokens_per_cam=ntb,
        band_per_cam={c: dict(top=pct([b[0] for b in bands[i]]), bottom=pct([b[1] for b in bands[i]]),
                              height_p50=float(np.median([b[1] - b[0] for b in bands[i]])),
                              scale_p50=float(np.median([b[2] for b in bands[i]])),
                              scale_over_base_p50=float(np.median([b[2] for b in bands[i]]) / sb),
                              tokens=sorted(set(int(b[3]) for b in bands[i])))
                      for i, c in enumerate(CR.QWEN_CAMS)},
        far_band_cover=dict(cover),
        far_band_cover_rate={b: round(cover[f"{b}|in"] / max(cover[f"{b}|in"] + cover[f"{b}|out"], 1), 4) for b in farbins},
        far_height_px_base=dict(hb), far_height_px_crop=dict(hc),
        far_box_z=pct(zc),
        tiles={nt: dict(cols=CR.tile_cols(nt), scale_p50=float(np.median([x[0] for x in tsc[nt]])),
                        scale_over_base_p50=float(np.median([x[0] for x in tsc[nt]]) / sb),
                        tokens_per_frame_p50=float(np.median([x[1] for x in tsc[nt]])) * 6 * nt,
                        far_height_px=dict(htile[nt])) for nt in NTILES}, wall_s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:6000])


if __name__ == "__main__":
    main()
