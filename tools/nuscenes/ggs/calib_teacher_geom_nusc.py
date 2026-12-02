# 신규(2026-12-01): GGS-N 교사 Gaussian 보정(nuScenes) — NAVSIM tools/navsim/ggs/calib_teacher_geom.py(읽기만)와 같은 정의·같은 키(ggs_teacher.CALIB_KEYS).
#   자료 = nuScenes train 겹 A(미세조정 겹)만. 평가 겹 B·val 은 쓰지 않는다. LiDAR 점은 쓰지 않는다(GT 상자·GT 정답 답만).
#   차이점(nuScenes):
#     - 프레임: 교사 기하 npz 는 GGS 프레임(x 전방·y 왼쪽, 원점 라이다 수평 위치). GT 상자(라이다 프레임)를 같은 회전으로 옮겨 비교.
#     - 높이 원점: GGS 머리는 지도 Gaussian 을 z = 0(지면)에 둔다(NAVSIM ego 원점 = 지면). nuScenes 라이다 원점은 지면 위 lidar_height(≈1.84 m)라
#       GGS 프레임 z 를 '지면 기준'(z_g = z_lidar + lidar_height)으로 정의하고 z_center 도 지면 기준으로 낸다. 카메라 투영 쪽 보정은
#       nuScenes 결선(ggs_nusc.py)이 projection_mat 에 같은 변환을 곱해 맞춘다. lidar_height 는 info pkl lidar2ego_translation z 의 중앙값(추가 키).
#     - 클래스: GT 이름을 build_teacher_geom_nusc.TO_GGS 로 7 클래스에 대응(5·6 은 자료 없음 → 기본값, 불투명도 로짓 0 = 0.5... 라플라스 (0+1)/(0+2)).
#     - GT 미래 증분 0.5 s(gt_agent_fut_trajs 12 × 0.5 s) — 1/2/3 s = 누적 2/4/6 번째.
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/calib_teacher_geom_nusc.py --geom results/ggs_nusc_20261201/teacher_geom_nusc_train.npz \
#           --pkl results/ggs_nusc_20261201/infos/nuscenes_infos_ggsA_train.pkl --out results/ggs_nusc_20261201/calib_teacher_geom_nusc.json
import argparse
import json
import math
import os
import pickle  # 프로젝트 자체 info pkl(신뢰 자료)만 읽는다
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "ggs"))
import common_v2 as C  # noqa: E402
from build_teacher_geom_nusc import TO_GGS, encode  # noqa: E402
from calib_teacher_geom import EDGES, fit_ab, robust_std  # noqa: E402  (NAVSIM 보정과 같은 함수 — 읽기만)

GT_ANS = os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_train.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--gt-ans", default=GT_ANS)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "ggsB" in a.pkl or "val" in os.path.basename(a.pkl):
        raise SystemExit("보정은 미세조정 겹 A 로만(평가 겹 B·val 금지)")
    t0 = time.time()
    z = np.load(a.geom)
    gz = {k: z[k] for k in ("tokens", "obj", "mp")}
    gidx = {t: i for i, t in enumerate(gz["tokens"].astype(str))}
    infos = pickle.load(open(a.pkl, "rb"))["infos"]
    sel = [inf for k, inf in enumerate(infos) if k % a.stride == 0]
    lh = float(np.median([inf["lidar2ego_translation"][2] for inf in sel]))
    print(f"보정 표본 {len(sel)} (stride {a.stride}), lidar_height {lh:.4f}", flush=True)
    rec = []
    fut = {k: [] for k in range(4)}
    zc = {c: [] for c in range(7)}; hh = {c: [] for c in range(7)}
    for inf in sel:
        o = gz["obj"][gidx[inf["token"]]]
        gb = np.asarray(inf["gt_boxes"]).reshape(-1, 7); gn = np.asarray(inf["gt_names"]).reshape(-1).astype(str)
        g7 = np.array([TO_GGS.get(nm, -1) for nm in gn], dtype=int)
        gxy = np.stack([gb[:, 1], -gb[:, 0]], -1)                          # 라이다 → GGS 회전
        gf = np.asarray(inf["gt_agent_fut_trajs"], float).reshape(len(gb), 12, 2)
        gf = np.stack([gf[..., 1], -gf[..., 0]], -1)
        gm = np.asarray(inf["gt_agent_fut_masks"]).reshape(len(gb), 12)
        for c in range(7):
            m = g7 == c
            zc[c] += (gb[m, 2] + lh).tolist(); hh[c] += gb[m, 5].tolist()
        for k in range(8):
            if o[k, 0] < 0.5:
                continue
            c = int(o[k, 1]); p = o[k, 2:4].astype(float)
            m = np.where(g7 == c)[0]
            r = float(np.linalg.norm(p))
            if len(m) == 0:
                rec.append((c, r, np.inf, np.nan, np.nan)); continue
            dd = np.linalg.norm(gxy[m] - p, axis=1)
            j = m[int(dd.argmin())]; d = float(dd.min())
            u = p / max(r, 1e-3); v = np.array([-u[1], u[0]])
            res = gxy[j] - p
            rec.append((c, r, d, float(res @ u), float(res @ v)))
            if d < 2.0 and o[k, 7] == 1:
                fut[0].append(float(np.linalg.norm(res)))
                cum = np.cumsum(gf[j], 0)
                for s in (1, 2, 3):
                    f = o[k, 9 + 2 * (s - 1): 11 + 2 * (s - 1)]
                    if np.isfinite(f).all() and gm[j, :2 * s].all():
                        fut[s].append(float(np.linalg.norm(gxy[j] + cum[2 * s - 1] - (p + f))))
    R = np.array(rec, dtype=float)
    cls, r, d = R[:, 0].astype(int), R[:, 1], R[:, 2]
    rb = np.clip(np.searchsorted(EDGES[1:-1], r, side="right"), 0, len(EDGES) - 2)
    logit = np.zeros((7, len(EDGES) - 1)); cnt = np.zeros_like(logit)
    for c in range(7):
        for b in range(len(EDGES) - 1):
            m = (cls == c) & (rb == b)
            k = int((d[m] < 2.0).sum()); n = int(m.sum())
            p = (k + 1) / (n + 2)
            logit[c, b] = math.log(p / (1 - p)); cnt[c, b] = n
    g4 = d < 4.0
    rc = np.array([5.0, 15.0, 25.0, 40.0]); sdr = np.full(4, np.nan); sdt = np.full(4, np.nan); nb = np.zeros(4)
    for b in range(4):
        m = g4 & (rb == b)
        nb[b] = m.sum(); sdr[b] = robust_std(R[m, 3]); sdt[b] = robust_std(R[m, 4])
    sig_r, sig_t = fit_ab(rc, sdr, nb), fit_ab(rc, sdt, nb)
    rms = [math.sqrt(np.mean(np.square(fut[k]))) if fut[k] else float("nan") for k in range(4)]
    cs = [max(0.0, (rms[k] ** 2 - rms[0] ** 2)) / k ** 2 for k in (1, 2, 3) if np.isfinite(rms[k])]
    sig_fut = math.sqrt(np.mean(cs) / 2.0) if cs else 0.5
    want = {inf["token"] for inf in sel}
    mres = {0: [], 1: []}; mhit = {0: [0, 0], 1: [0, 0]}; ngt = 0
    for line in open(a.gt_ans):
        i = line.find('"token": "'); tok = line[i + 10:i + 42]
        if tok not in want:
            continue
        _, mg, _ = encode(C.parse_answer(json.loads(line)["answer"]))
        mt = gz["mp"][gidx[tok]]; ngt += 1
        if mg[0] < 0.5 or mt[0] < 0.5:
            continue
        for s in range(3):
            for q in range(4):
                kind = q // 2; vt, vg = mt[4 + 4 * s + q], mg[4 + 4 * s + q]
                if np.isfinite(vt):
                    mhit[kind][1] += 1
                    if np.isfinite(vg):
                        mres[kind].append(float(vt - vg))
                        mhit[kind][0] += int(abs(vt - vg) < 1.0)
    map_sig = [max(robust_std(mres[0]), 0.1), max(robust_std(mres[1]), 0.1)]
    map_lg = [math.log((mhit[k][0] + 1) / (mhit[k][1] - mhit[k][0] + 1)) for k in (0, 1)]
    calib = dict(sig_r=sig_r, sig_t=sig_t, sig_fut=float(sig_fut),
                 z_center=[float(np.median(zc[c])) if zc[c] else 0.5 for c in range(7)],
                 height=[float(np.median(hh[c])) if hh[c] else 1.0 for c in range(7)],
                 range_edges=EDGES, obj_logit0=logit.tolist(), map_sig_lat=map_sig, map_sig_long=10.0 / math.sqrt(12.0), map_logit0=map_lg,
                 lidar_height=lh)
    diag = dict(n_tokens=len(sel), n_teacher_obj=len(R), prec2m=float((d < 2).mean()), prec4m=float((d < 4).mean()),
                bin_n=nb.tolist(), bin_sd_r=sdr.tolist(), bin_sd_t=sdt.tolist(), fut_rms=rms, fut_n=[len(fut[k]) for k in range(4)],
                obj_cnt=cnt.tolist(), map_n=[len(mres[0]), len(mres[1])], map_hit=mhit, n_gt_ans=ngt, seconds=time.time() - t0)
    json.dump(dict(calib=calib, diag=diag, note="nuScenes train 겹 A 만, LiDAR 점 미사용, z 는 지면 기준(라이다 z + lidar_height)"),
              open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(calib=calib, diag=diag), ensure_ascii=False, indent=1), "\nCALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
