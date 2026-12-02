# 수정(2026-11-17): 새 파일 — 모델 3D 추정의 정량 비교(전체 val 6,019 표본, CPU).
#   (1) 센서 기준값 캐시(한 번만): GT 상자마다 키프레임 LiDAR 상자 안 점의 BEV 거리 중앙값(= LiDAR 로 본 거리),
#       5 레이더 키프레임 sweep 의 상자(BEV, 여유 0.5 m) 안 점의 자차 운동 보정 지름 방향 속도.
#   (2) 변형(results.pkl)마다: 예측을 GT 에 매칭(같은 클래스·BEV 중심 거리 ≤ 2 m·점수 내림차순 탐욕·점수 ≥ --score_thr)한 뒤
#       - 중심 거리 오차 = |예측 중심 BEV 거리 − GT 중심 BEV 거리|, LiDAR 거리 구간별
#       - 지름 방향 속도 오차(레이더 기준) = 상자 안 레이더 점마다 (예측 속도·u_i − 레이더 지름 속도_i) 의 중앙값의 절댓값
#         (u_i = 레이더 센서→점 BEV 단위 벡터). 같은 식에 GT 속도를 넣은 값 = 레이더 자체 잡음·GT 차이(하한 참고).
#   두 변형 비교는 "두 변형 모두에서 매칭된 GT 상자"(짝 비교)로 한다.
# 사용:
#   python quant.py build_ref --workers 32                          # results/pseudo3d_20261117/sensor_ref.pkl
#   python quant.py eval --variant lang_on=results/eval_prevfinal_m0_ema_det_sel/results.pkl \
#                        --variant gate0=results/pseudo3d_20261117/gate0_m0/results.pkl [--variant lidar_tok=...]
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

OUTDIR = os.path.join(C.ROOT, "results/pseudo3d_20261117")
REF = os.path.join(OUTDIR, "sensor_ref.pkl")
RANGE_BINS = [0, 10, 20, 30, 40, 50]
_NUSC = None


def _ref_one(idx):
    info = INFOS[idx]
    gb = np.asarray(info["gt_boxes"], np.float64)
    names = np.asarray(info["gt_names"])
    lab = np.array([C.DET_CLASSES.index(n) if n in C.DET_CLASSES else -1 for n in names], int)
    rng = np.linalg.norm(gb[:, :2], axis=1) if len(gb) else np.zeros(0)
    keep = (lab >= 0) & np.asarray(info["valid_flag"], bool) & (rng <= 50.0)
    pts = C.load_lidar_keyframe(info)
    rad = C.load_radar(_NUSC, info, nsweeps=1)
    out = dict(idx=idx, keep=keep, labels=lab, boxes=gb, vel=np.asarray(info["gt_velocity"], np.float64),
               lidar_n=np.zeros(len(gb), int), lidar_rng=np.full(len(gb), np.nan), radar=[None] * len(gb))
    for i in np.where(keep)[0]:
        m = C.points_in_box(pts[:, :3], gb[i])
        out["lidar_n"][i] = int(m.sum())
        if m.any():
            out["lidar_rng"][i] = float(np.median(np.linalg.norm(pts[m, :2], axis=1)))
        if len(rad["xy"]):
            mr = C.points_in_box(rad["xy"], gb[i], margin=0.5, use_z=False)
            if mr.any():
                d = rad["xy"][mr] - rad["origin"][mr]
                u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
                r = np.sum(rad["v"][mr] * u, 1)   # vx_comp, vy_comp 는 지름 방향 성분 → u 에 사영하면 부호 있는 지름 속도
                out["radar"][i] = (u, r)
    return out


def build_ref(args):
    global INFOS, _NUSC
    from multiprocessing import Pool
    from nuscenes.nuscenes import NuScenes
    INFOS = C.load_infos()
    _NUSC = NuScenes(version="v1.0-trainval", dataroot=C.DATAROOT, verbose=False)
    os.makedirs(OUTDIR, exist_ok=True)
    with Pool(args.workers) as p:   # fork: INFOS·_NUSC 는 부모에서 읽어 공유
        refs = p.map(_ref_one, range(len(INFOS)), chunksize=16)
    with open(REF, "wb") as f:
        pickle.dump(refs, f)
    print("saved", REF, len(refs))


def per_variant(refs, res, score_thr):
    """GT 상자 단위 기록: (표본, gt 색인) → dict(err_rng, err_vel_radar, err_vel_gt2d, rng_lidar, ...)."""
    rec = {}
    for ref, r in zip(refs, res):
        keep = ref["keep"]
        gi = np.where(keep)[0]
        if not len(gi):
            continue
        sm = r["scores"] >= score_thr
        pb, pl, ps = r["boxes"][sm], r["labels"][sm], r["scores"][sm]
        m = C.match_preds(ref["boxes"][gi], ref["labels"][gi], pb, pl, ps)
        for k, j in m.items():
            i = gi[k]
            g, p = ref["boxes"][i], pb[j]
            e = dict(rng_gt=float(np.linalg.norm(g[:2])), rng_lidar=float(ref["lidar_rng"][i]),
                     lidar_n=int(ref["lidar_n"][i]), cls=int(ref["labels"][i]),
                     err_rng=float(np.linalg.norm(p[:2]) - np.linalg.norm(g[:2])),
                     err_ctr=float(np.linalg.norm(p[:2] - g[:2])),
                     err_rng_vs_lidar=float(np.linalg.norm(p[:2]) - ref["lidar_rng"][i]),
                     gt_rng_vs_lidar=float(np.linalg.norm(g[:2]) - ref["lidar_rng"][i]),
                     err_vel_gt2d=float(np.linalg.norm(p[7:9] - ref["vel"][i])) if np.isfinite(ref["vel"][i]).all() else np.nan,
                     gt_speed=float(np.linalg.norm(ref["vel"][i])) if np.isfinite(ref["vel"][i]).all() else np.nan)
            rd = ref["radar"][i]
            if rd is not None:
                u, rr = rd
                e["err_vel_radar"] = float(np.median(u @ p[7:9] - rr))
                e["gt_vel_radar"] = float(np.median(u @ ref["vel"][i] - rr)) if np.isfinite(ref["vel"][i]).all() else np.nan
                e["radar_n"] = len(rr)
            rec[(ref["idx"], int(i))] = e
    return rec


def summarize(recs, names):
    common_keys = set.intersection(*[set(r) for r in recs.values()])
    rows = []
    bins = list(zip(RANGE_BINS[:-1], RANGE_BINS[1:])) + [(0, 50)]
    for lo, hi in bins:
        sel = [k for k in common_keys if recs[names[0]][k]["lidar_n"] >= 3
               and lo <= recs[names[0]][k]["rng_lidar"] < hi]
        row = dict(bin=f"{lo}-{hi} m", n=len(sel))
        for nm in names:
            R = recs[nm]
            er = np.array([R[k]["err_rng"] for k in sel])
            ec = np.array([R[k]["err_ctr"] for k in sel])
            row[f"{nm}:rng_MAE"] = float(np.mean(np.abs(er))) if len(sel) else np.nan
            row[f"{nm}:rng_bias"] = float(np.mean(er)) if len(sel) else np.nan
            row[f"{nm}:ctr_MAE"] = float(np.mean(ec)) if len(sel) else np.nan
            row[f"{nm}:rng_vs_lidar_med"] = float(np.median([R[k]["err_rng_vs_lidar"] for k in sel])) if len(sel) else np.nan
        row["gt_rng_vs_lidar_med"] = float(np.median([recs[names[0]][k]["gt_rng_vs_lidar"] for k in sel])) if len(sel) else np.nan
        # 레이더
        selr = [k for k in sel if "err_vel_radar" in recs[names[0]][k]]
        row["n_radar"] = len(selr)
        for nm in names:
            R = recs[nm]
            row[f"{nm}:vrad_MAE"] = float(np.mean([abs(R[k]["err_vel_radar"]) for k in selr])) if selr else np.nan
            v2 = [R[k]["err_vel_gt2d"] for k in sel if np.isfinite(R[k]["err_vel_gt2d"])]
            row[f"{nm}:v2d_vs_gt_MAE"] = float(np.mean(v2)) if v2 else np.nan
        g = [abs(recs[names[0]][k]["gt_vel_radar"]) for k in selr if np.isfinite(recs[names[0]][k]["gt_vel_radar"])]
        row["gt_vrad_MAE(radar floor)"] = float(np.mean(g)) if g else np.nan
        rows.append(row)
    # 움직이는 물체(GT 속력 ≥ 1 m/s)만, 전체 0~50 m
    sel = [k for k in common_keys if np.isfinite(recs[names[0]][k]["gt_speed"]) and recs[names[0]][k]["gt_speed"] >= 1.0
           and "err_vel_radar" in recs[names[0]][k]]
    mov = dict(bin="moving (GT ≥1 m/s), radar-hit", n=len(sel))
    for nm in names:
        mov[f"{nm}:vrad_MAE"] = float(np.mean([abs(recs[nm][k]["err_vel_radar"]) for k in sel])) if sel else np.nan
    mov["gt_vrad_MAE(radar floor)"] = float(np.mean([abs(recs[names[0]][k]["gt_vel_radar"]) for k in sel])) if sel else np.nan
    counts = {nm: len(recs[nm]) for nm in names}
    return rows, mov, counts, len(common_keys)


def paired_bootstrap(recs, a, b, key, sel, n=2000, seed=0):
    """짝 차이(b − a)의 평균과 95 % 구간. 같은 장면 안 물체끼리 상관이 있으므로 장면 단위 군집 부트스트랩."""
    scene = [INFO_SCENE[k[0]] for k in sel]
    d = np.array([abs(recs[b][k][key]) - abs(recs[a][k][key]) for k in sel])
    us, inv = np.unique(scene, return_inverse=True)
    ssum = np.bincount(inv, weights=d, minlength=len(us)); scnt = np.bincount(inv, minlength=len(us))
    rs = np.random.RandomState(seed)
    bs = []
    for _ in range(n):
        j = rs.randint(0, len(us), len(us))
        bs.append(ssum[j].sum() / scnt[j].sum())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def evaluate(args):
    global INFO_SCENE
    INFO_SCENE = [i["scene_token"] for i in C.load_infos()]
    refs = pickle.load(open(REF, "rb"))
    names, recs = [], {}
    for v in args.variant:
        nm, path = v.split("=", 1)
        print("load", nm, path, flush=True)
        recs[nm] = per_variant(refs, C.load_results(path), args.score_thr)
        names.append(nm)
    rows, mov, counts, ncommon = summarize(recs, names)
    out = dict(score_thr=args.score_thr, matched=counts, paired=ncommon, rows=rows, moving=mov, variants=args.variant)
    if len(names) >= 2:
        common = set.intersection(*[set(r) for r in recs.values()])
        sel = [k for k in common if recs[names[0]][k]["lidar_n"] >= 3]
        selr = [k for k in sel if "err_vel_radar" in recs[names[0]][k]]
        out["paired_diff"] = {}
        for nm in names[1:]:
            out["paired_diff"][f"{nm} - {names[0]}"] = dict(
                rng_MAE=paired_bootstrap(recs, names[0], nm, "err_rng", sel),
                vrad_MAE=paired_bootstrap(recs, names[0], nm, "err_vel_radar", selr))
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, "quant.json"), "w"), indent=1)
    pickle.dump(recs, open(os.path.join(OUTDIR, "quant_records.pkl"), "wb"))  # 큰 파일은 results/ 쪽
    md = write_md(out, names)
    open(os.path.join(args.out, "quant.md"), "w").write(md)
    print(md)
    plot(out, names, args.out)


def write_md(out, names):
    L = [f"score ≥ {out['score_thr']}, matched GT boxes per variant: {out['matched']}, paired (matched in all): {out['paired']}", ""]
    hdr = ["LiDAR range bin", "n"] + [f"range |err| {n}" for n in names] + [f"range bias {n}" for n in names] + \
          ["GT ctr − LiDAR med"] + ["n radar"] + [f"radial v |err| vs radar {n}" for n in names] + ["GT vs radar (floor)"] + \
          [f"2D v err vs GT {n}" for n in names]
    L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
    for r in out["rows"]:
        cells = [r["bin"], str(r["n"])] + [f"{r[n + ':rng_MAE']:.3f}" for n in names] + [f"{r[n + ':rng_bias']:+.3f}" for n in names] + \
                [f"{r['gt_rng_vs_lidar_med']:+.2f}", str(r["n_radar"])] + [f"{r[n + ':vrad_MAE']:.3f}" for n in names] + \
                [f"{r['gt_vrad_MAE(radar floor)']:.3f}"] + [f"{r[n + ':v2d_vs_gt_MAE']:.3f}" for n in names]
        L.append("| " + " | ".join(cells) + " |")
    m = out["moving"]
    L += ["", f"Moving objects (GT speed ≥ 1 m/s) with radar hits, n={m['n']}: " +
          ", ".join(f"{n} radial |err| {m[n + ':vrad_MAE']:.3f} m/s" for n in names) +
          f", GT-vs-radar floor {m['gt_vrad_MAE(radar floor)']:.3f} m/s"]
    for k, v in out.get("paired_diff", {}).items():
        L.append(f"Paired difference ({k}), mean [95% scene-cluster bootstrap]: range |err| {v['rng_MAE'][0]:+.4f} m "
                 f"[{v['rng_MAE'][1]:+.4f}, {v['rng_MAE'][2]:+.4f}], radial-velocity |err| {v['vrad_MAE'][0]:+.4f} m/s "
                 f"[{v['vrad_MAE'][1]:+.4f}, {v['vrad_MAE'][2]:+.4f}]")
    return "\n".join(L) + "\n"


def plot(out, names, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = out["rows"][:-1]
    x = np.arange(len(rows)); w = 0.8 / (len(names) + 1)
    cols = ["#1f5fa8", "#d1495b", "#2a9d8f", "#8d6cab", "#e9a03b"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, n in enumerate(names):
        axs[0].bar(x + k * w, [r[n + ":rng_MAE"] for r in rows], w, color=cols[k % 5], label=n)
        axs[1].bar(x + k * w, [r[n + ":vrad_MAE"] for r in rows], w, color=cols[k % 5], label=n)
    axs[1].bar(x + len(names) * w, [r["gt_vrad_MAE(radar floor)"] for r in rows], w, color="#9e9e9e", label="GT vs radar (floor)")
    for ax, t, yl in ((axs[0], "Center range error vs GT (matched, paired)", "mean |Δrange| (m)"),
                      (axs[1], "Radial velocity error vs real radar", "mean |Δv_radial| (m/s)")):
        ax.set_xticks(x + w * (len(names) - (0 if ax is axs[1] else 1)) / 2)
        ax.set_xticklabels([f"{r['bin']}\n(n={r['n'] if ax is axs[0] else r['n_radar']})" for r in rows], fontsize=7)
        ax.set_title(t, fontsize=9); ax.set_ylabel(yl, fontsize=8); ax.set_xlabel("LiDAR-derived object range", fontsize=8)
        ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "quant_range_bins.png"), dpi=200)
    print("saved", os.path.join(outdir, "quant_range_bins.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build_ref", "eval"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--score_thr", type=float, default=0.3)
    ap.add_argument("--out", default=os.path.join(C.ROOT, "docs/figures/pseudo3d_20261117"))
    a = ap.parse_args()
    build_ref(a) if a.cmd == "build_ref" else evaluate(a)
