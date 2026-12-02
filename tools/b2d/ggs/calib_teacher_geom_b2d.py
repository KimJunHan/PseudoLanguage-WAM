# 신규(2026-12-01): B2D GGS 교사 Gaussian 보정(초안). NAVSIM tools/navsim/ggs/calib_teacher_geom.py 와 같은 키·같은 규칙
#   (ggs_teacher.CALIB_KEYS, validate_calib 형식)을 B2D GT 로 만든다. CPU 전용, 기존 소스 무수정. LiDAR 점은 쓰지 않는다(GT 상자·GT 답만).
#   보정 자료 = 관문 평가에 쓰지 않을 부분만: 기본 --parts train.A(교사 B 의 답, 교차 적합). 관문 선택은 train.B 부분집합 → val 1 회 판정으로
#   쓸 것(train.A 를 관문 선택에 다시 쓰지 말 것 — json 의 used_parts 에 기록).
#   좌표: 모두 ego_flu(x 전방, y 왼쪽, 원점 = B2D 라이다 원점). GT 라이다 (x 오른쪽, y 전방) → ego_flu: x_e = y_l, y_e = −x_l.
#   클래스: build_teacher_geom_b2d.B2D_TO_7 (car·van·truck→0, ped→1, bicycle→2, cone→3, light→4(barrier 칸), sign→5(czone_sign 칸), others→6).
#   GT 미래(sig_fut): dataset.get_agent_trajs 와 같은 식 — 현재 라이다 프레임에서 같은 gt_id 의 npc2world 원점 변위(10·20·30 프레임 뒤 = 1/2/3 s)를
#     현재 상자 중심에 더한 것(교사 답의 미래 = 같은 정의의 누적 변위).
#   지도: 교사 차선·경계 횡거리 vs 같은 문법의 GT 답(teacher_gt_b2d_train.jsonl 'answer') 횡거리.
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/ggs/calib_teacher_geom_b2d.py \
#           --geom results/ggs_b2d_20261201/teacher_geom_b2d.npz --out results/ggs_b2d_20261201/calib_teacher_geom_b2d.json [--stride 2]
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_teacher_geom_b2d as G  # noqa: E402

EDGES = [0.0, 10.0, 20.0, 30.0, 1000.0]
GT_ANS = "/home1/irteam/data-vol1/dl/b2d_v2/teacher/gt_v2_sensor_b2d/teacher_gt_b2d_train.jsonl"


def robust_std(x):
    x = np.asarray(x)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def fit_ab(rc, sd, n):
    ok = np.isfinite(sd) & (n >= 30)
    if ok.sum() == 0:
        raise RuntimeError(f"sig 적합 구간 없음: sd {sd}, n {n}")
    A = np.stack([np.ones(ok.sum()), rc[ok]], 1); w = np.sqrt(n[ok])
    ab = np.linalg.lstsq(A * w[:, None], sd[ok] * w, rcond=None)[0]
    return [max(float(ab[0]), 0.1), max(float(ab[1]), 0.0)]


def l2f(xy):
    xy = np.asarray(xy, np.float64)
    return np.stack([xy[..., 1], -xy[..., 0]], -1)


def gt_flu(inf):
    """학습 GT 정의 상자 → ego_flu 중심 (N,2), cls7 (N,), z, h, gt_id."""
    gb, gn = G.gt_lidar(inf)
    ids = np.asarray(inf["gt_ids"]).reshape(-1)
    keep = (np.asarray(inf["num_points"]).reshape(-1) != 0) & np.isin(np.asarray(inf["gt_names"]).astype(str), G.B.DET_CLASSES)
    ids = ids[keep]
    c7 = np.array([G.B2D_TO_7[n] for n in gn], int)
    return l2f(gb[:, :2]), c7, gb[:, 2], gb[:, 5], ids


def npc_xy_in(inf_ref, inf, gid):
    """inf 프레임의 gt_id 원점(npc2world)을 inf_ref 라이다 프레임 xy 로."""
    j = np.where(np.asarray(inf["gt_ids"]).reshape(-1) == gid)[0]
    if len(j) == 0:
        return None
    T = inf_ref["sensors"]["LIDAR_TOP"]["world2lidar"] @ inf["npc2world"][j[0]]
    return T[:2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--parts", nargs="+", default=["train.A"])
    ap.add_argument("--gt-ans", default=GT_ANS)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    if any(not p.startswith("train.") for p in a.parts):
        raise ValueError(f"보정은 train 부분만: {a.parts}")
    G.configure()
    _z = np.load(a.geom)
    gz = {k: _z[k] for k in ("tokens", "obj", "mp", "part")}
    toks = gz["tokens"].astype(str)
    sel_i = [i for i in np.where(np.isin(gz["part"].astype(str), a.parts))[0]][:: a.stride]
    print(f"보정 표본 {len(sel_i)} (부분 {a.parts}, stride {a.stride})", flush=True)
    infos, key = G.load_infos(("train",))
    tr = infos["train"]
    rec = []
    fut = {k: [] for k in range(4)}
    zc = {c: [] for c in range(7)}; hh = {c: [] for c in range(7)}
    n_fut_missing_frame = 0
    for i in sel_i:
        clip, kf = toks[i].rsplit("/", 1)
        sp, j = key[(clip, int(kf))]
        if sp != "train":
            raise RuntimeError(f"train 부분 token 이 train info 에 없다: {toks[i]}")
        inf = tr[j]
        gxy, gc, gzc, gh, gid = gt_flu(inf)
        for c in range(7):
            m = gc == c
            zc[c] += gzc[m].tolist(); hh[c] += gh[m].tolist()
        o = gz["obj"][i]
        for k in range(8):
            if o[k, 0] < 0.5:
                continue
            c = int(o[k, 1]); p = o[k, 2:4].astype(np.float64)
            m = np.where(gc == c)[0]
            r = float(np.linalg.norm(p))
            if len(m) == 0:
                rec.append((c, r, np.inf, np.nan, np.nan)); continue
            dd = np.linalg.norm(gxy[m] - p, axis=1)
            jj = m[int(dd.argmin())]; d = float(dd.min())
            u = p / max(r, 1e-3); v = np.array([-u[1], u[0]])
            res = gxy[jj] - p
            rec.append((c, r, d, float(res @ u), float(res @ v)))
            if d < 2.0 and o[k, 7] == 1:
                fut[0].append(float(np.linalg.norm(res)))
                p0 = npc_xy_in(inf, inf, gid[jj])
                for s in (1, 2, 3):
                    f = o[k, 9 + 2 * (s - 1): 11 + 2 * (s - 1)]
                    kk = (clip, int(kf) + 10 * s)
                    if not np.isfinite(f).all():
                        continue
                    if kk not in key:
                        n_fut_missing_frame += 1; continue
                    pf = npc_xy_in(inf, tr[key[kk][1]], gid[jj])
                    if pf is None or p0 is None:
                        continue
                    gtf = gxy[jj] + l2f(pf - p0)
                    fut[s].append(float(np.linalg.norm(gtf - (p + f))))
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
    # 지도: 교사 vs GT 답(같은 문법)
    want = {toks[i]: i for i in sel_i}
    mres = {0: [], 1: []}; mhit = {0: [0, 0], 1: [0, 0]}
    ngt = 0
    for line in open(a.gt_ans):
        q = line.find('"token": "'); e = line.find('"', q + 10)
        tok = line[q + 10:e]
        if tok not in want:
            continue
        dct = json.loads(line)
        assert dct["token"] == tok
        _, mg, _ = G.encode_b2d(G.B.parse_answer(dct["answer"]))
        mt = gz["mp"][want[tok]]
        ngt += 1
        if mg[0] < 0.5 or mt[0] < 0.5:
            continue
        for s in range(3):
            for qq in range(4):
                kind = qq // 2; vt, vg = mt[4 + 4 * s + qq], mg[4 + 4 * s + qq]
                if np.isfinite(vt):
                    mhit[kind][1] += 1
                    if np.isfinite(vg):
                        mres[kind].append(float(vt - vg))
                        mhit[kind][0] += int(abs(vt - vg) < 1.0)
    if ngt != len(want):
        raise RuntimeError(f"GT 답이 없는 보정 token {len(want) - ngt} 개")
    map_sig = [max(robust_std(mres[0]), 0.1), max(robust_std(mres[1]), 0.1)]
    map_lg = [math.log((mhit[k][0] + 1) / (mhit[k][1] - mhit[k][0] + 1)) for k in (0, 1)]
    calib = dict(sig_r=sig_r, sig_t=sig_t, sig_fut=float(sig_fut),
                 z_center=[float(np.median(zc[c])) if zc[c] else 0.5 for c in range(7)],
                 height=[float(np.median(hh[c])) if hh[c] else 1.0 for c in range(7)],
                 range_edges=EDGES, obj_logit0=logit.tolist(), map_sig_lat=map_sig, map_sig_long=10.0 / math.sqrt(12.0), map_logit0=map_lg)
    diag = dict(n_tokens=len(sel_i), n_teacher_obj=len(R), prec2m=float((d < 2).mean()), prec4m=float((d < 4).mean()),
                bin_n=nb.tolist(), bin_sd_r=sdr.tolist(), bin_sd_t=sdt.tolist(), fut_rms=rms, fut_n=[len(fut[k]) for k in range(4)],
                n_fut_missing_frame=n_fut_missing_frame, obj_cnt=cnt.tolist(), map_n=[len(mres[0]), len(mres[1])], map_hit=mhit,
                n_gt_ans=ngt, z_n=[len(zc[c]) for c in range(7)], cls7=G.CLS7_B2D_NAME, seconds=time.time() - t0)
    sys.path.insert(0, G.ROOT)
    from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_teacher import validate_calib   # 형식 검사(읽기·import 만)
    validate_calib(calib)
    json.dump(dict(calib=calib, diag=diag, used_parts=a.parts, stride=a.stride, geom=a.geom,
                   note="B2D train 한 겹(관문 선택·판정에 쓰지 말 것), ego_flu 좌표, LiDAR 점 미사용, z_center 는 라이다 원점 기준(지면 ≈ −1.84 m 아래)"),
              open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(calib=calib, diag=diag), ensure_ascii=False, indent=1), "\nCALIB_B2D_DONE", flush=True)


if __name__ == "__main__":
    main()
