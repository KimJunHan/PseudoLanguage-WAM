# 수정(2026-12-03): 센서 감독 교사 v4HS — 새 파일(CPU). 사용자 지시: "Qwen 모델을 SFT로 학습할때만 Depth Anything 모델과
#   레이더 라이다를 센서 데이터를 GT 값으로 사용해 Loss를 하나 붙여서" — 센서는 교사 SFT 감독 정답으로만 쓰고 어떤 모델의 입력도 아니다.
"""train 표본(data/infos/nuscenes_infos_train.pkl 순서)마다 교사 v4H 머리 입력과 같은 현재 프레임 6 캠 영상 토큰 3,072 개
(448×896 직접 resize, 14 px 패치 × 2×2 병합 = 28 px 칸 → 16×32/캠; 원본 1600×900 에서 칸 = 50 × 56.25 px, head_v4h.cam_rays 와 같은 순서)
에 대한 정답과, v4H 머리 GT 상자(head_gt_train.pkl 과 같은 순서)별 센서 측정 정답을 만든다.

토큰 깊이(카메라 z 깊이, 미터):
  LiDAR = LIDAR_TOP 키프레임 스윕(+ --lidar_sweeps 개 과거 스윕, infos sweeps 의 sensor2lidar 로 자차 운동 보정), 자차 몸체 상자 제외,
          카메라 sensor2lidar 역변환 → K → 칸. 칸별 log 간격 32 구간(1–60 m) 분포(비율) + 최솟값 + 중앙값. 점 ≥ 1 이면 src = 1.
  DA    = da_depth_v4hs.py 산출(DA V2 metric outdoor small) × 영상별 척도 s(= LiDAR 점 위치에서 z_LiDAR / z_DA 의 중앙값, 2–60 m 점 ≥ 100 개;
          모자라면 그 영상 DA 미사용). LiDAR 없는 칸에서만, 칸 7×7 부표본의 분포·최솟값·중앙값, 그 열에서 LiDAR 가 닿은 가장 위 칸보다 아래(하늘 제외 — DA 가 하늘을 20–30 m 로 냄, 육안 점검 12-03), DA 원값 중앙값 < 60 m·척도 뒤 ≤ 60 m 일 때 src = 2.
토큰 시선 속도(레이더): RADAR_* 5 개, 키프레임 + 과거 스윕(키프레임 기준 0.25 s 안), devkit 기본 필터, 스윕 시각 자차 자세로 라이다(키프레임)
  좌표 변환(자차 운동 보정), 점 위치를 측정 속도 벡터(vx_comp, vy_comp) × Δt 만큼 앞당김(이동 물체 번짐 보정). 레이더는 높이가 없어
  지면 위 0.25 / 0.75 / 1.25 m 기둥 점 3 개로 카메라에 투영, 칸마다 카메라 깊이가 가장 가까운 점의 시선 속도 v_r = v·u(u = 레이더 원점 → 점,
  채점기 exist_geom 과 같은 정의).
물체별(채점기 exist_geom._frame 과 같은 측정 규칙, 키프레임 스윕만):
  r_L_near = 상자 안 비지면 LiDAR 점(z > 지면 + 0.3, 점 ≥ 3) BEV 거리 5 백분위 → 머리 r_near 추가 정답
  vr_radar = 상자(여유 0.5 m, BEV) 안 레이더 점 v·u 중앙값 → 머리 v_radial 추가 정답
출력(data/vla_teacher/v4hs/):
  tok_train_hist.npy (N,3072,32) f16 · tok_train_dmin.npy / tok_train_dmed.npy (N,3072) f16 · tok_train_src.npy (N,3072) u1 ·
  tok_train_vr.npy (N,3072) f16(NaN = 레이더 없음) · obj_train.pkl {token: dict(r_L_near, vr_radar, n_l, n_r)} · targets_train.json(행 순서·통계)
사용: python tools/teacher_v4hs/sensor_targets_v4hs.py [--limit n] [--jobs 64] [--lidar_sweeps 0] [--coverage_probe 50]"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("tools/teacher_geometry_sensors", "tools/teacher_v4h"):
    sys.path.insert(0, os.path.join(ROOT, p))
import tg_common as T  # noqa: E402

OUT = os.path.join(ROOT, "data/vla_teacher/v4hs")
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]   # = head_v4h.CAM_ORDER
GH, GW = 16, 32
SRC_W, SRC_H = 1600.0, 900.0
CW, CH = SRC_W / GW, SRC_H / GH          # 원본 화소 기준 칸 50 × 56.25 (448×896 의 28 px 칸)
NB, D_LO, D_HI = 32, 1.0, 60.0
EDGES = np.exp(np.linspace(np.log(D_LO), np.log(D_HI), NB + 1))
DA_H, DA_W = 112, 224
DA_SKY = 60.0                             # DA 원값(척도 전) 칸 중앙값 ≥ 60 m = 하늘·무한 원경 → DA 정답 없음
RADAR_WIN = 0.25                          # s
PILLAR = (0.25, 0.75, 1.25)               # 지면 위 높이(m)
EGO_BOX = (1.5, 3.0)                      # 라이다 좌표 |x| < 1.5 ∧ |y| < 3.0 = 자차 몸체(제외)
NTOK = len(CAMS) * GH * GW
G = {}


def _init(state):
    G.update(state)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def load_lidar(info, n_sweeps):
    pts = np.fromfile(os.path.join(ROOT, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    allp = [pts]
    for sw in info["sweeps"][:n_sweeps]:
        p = np.fromfile(os.path.join(ROOT, sw["data_path"]), dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
        allp.append(p @ np.asarray(sw["sensor2lidar_rotation"]).T + np.asarray(sw["sensor2lidar_translation"]))
    return pts, np.concatenate(allp, 0)


def project(info, cam, p):
    c = info["cams"][cam]
    R = np.asarray(c["sensor2lidar_rotation"], float); t = np.asarray(c["sensor2lidar_translation"], float)
    K = np.asarray(c["cam_intrinsic"], float)
    pc = (p - t) @ R                                  # 라이다 → 카메라
    z = pc[:, 2]
    ok = z > 0.5
    uv = (pc[ok] @ K.T)
    u = uv[:, 0] / uv[:, 2]; v = uv[:, 1] / uv[:, 2]
    inb = (u >= 0) & (u < SRC_W) & (v >= 0) & (v < SRC_H)
    idx = np.where(ok)[0][inb]
    return idx, u[inb], v[inb], z[ok][inb]


def tok_of(u, v):
    return (np.floor(v / CH).astype(int).clip(0, GH - 1) * GW + np.floor(u / CW).astype(int).clip(0, GW - 1))


def hist_rows(tok, d, n):
    """칸 색인 tok, 깊이 d → (n, NB) 비율, 최솟값, 중앙값, 점 수."""
    b = np.clip(np.searchsorted(EDGES, d, side="right") - 1, 0, NB - 1)
    H = np.zeros((n, NB), np.float64)
    np.add.at(H, (tok, b), 1.0)
    cnt = H.sum(1)
    dmin = np.full(n, np.nan); dmed = np.full(n, np.nan)
    if len(tok):
        o = np.lexsort((d, tok)); ts, ds = tok[o], d[o]
        st = np.searchsorted(ts, np.arange(n), "left"); en = np.searchsorted(ts, np.arange(n), "right")
        for k in np.where(en > st)[0]:
            seg = ds[st[k]:en[k]]
            dmin[k] = seg[0]; dmed[k] = np.median(seg)
    H = H / np.maximum(cnt, 1)[:, None]
    return H, dmin, dmed, cnt


def radar_points(lst, key_only):
    """lst: [(path, R, t, dt, is_key)] → pts (N,2) 라이다 BEV(Δt 보정), vel (N,2), origin (N,2)."""
    from nuscenes.utils.data_classes import RadarPointCloud
    P, V, O = [], [], []
    for path, R, t, dt, is_key in lst:
        if key_only and not is_key:
            continue
        pc = RadarPointCloud.from_file(path)
        p = pc.points
        if p.shape[1] == 0:
            continue
        xyz = (R @ p[:3]).T + t
        v = (R @ np.vstack([p[8], p[9], np.zeros(p.shape[1])])).T
        P.append(xyz[:, :2] + v[:, :2] * dt); V.append(v[:, :2]); O.append(np.repeat(t[None, :2], len(xyz), 0))
    if not P:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(P), np.concatenate(V), np.concatenate(O)


def _sample(i):
    info = G["infos"][i]; tok = info["token"]
    kp, pts = load_lidar(info, G["lidar_sweeps"])
    body = (np.abs(pts[:, 0]) < EGO_BOX[0]) & (np.abs(pts[:, 1]) < EGO_BOX[1])
    pts_c = pts[~body]
    rr = np.hypot(kp[:, 0], kp[:, 1])
    gsel = (rr > 3) & (rr < 20) & (kp[:, 2] < -1.0)
    zg = float(np.median(kp[gsel, 2])) if gsel.sum() > 50 else -1.84
    hist = np.zeros((NTOK, NB), np.float32); dmin = np.full(NTOK, np.nan, np.float32); dmed = np.full(NTOK, np.nan, np.float32)
    src = np.zeros(NTOK, np.uint8); vr_t = np.full(NTOK, np.nan, np.float32)
    st = dict(da_scale=[], da_used=0, lidar_tok=0, da_tok=0, radar_tok=0)
    da = G["da"][i] if G["da"] is not None else None
    # 레이더(다중 스윕, 토큰용)
    rp, rv, ro = radar_points(G["radar"][tok], key_only=False)
    for ci, cam in enumerate(CAMS):
        sl = slice(ci * GH * GW, (ci + 1) * GH * GW)
        idx, u, v, z = project(info, cam, pts_c)
        tk = tok_of(u, v)
        H, mn, md, cnt = hist_rows(tk, z, GH * GW)
        has = cnt >= 1
        hist[sl][has] = H[has]; dmin[sl][has] = mn[has]; dmed[sl][has] = md[has]; src[sl][has] = 1
        st["lidar_tok"] += int(has.sum())
        if da is not None:
            d = da[ci].astype(np.float64)
            r_ = np.floor(v * DA_H / SRC_H).astype(int).clip(0, DA_H - 1); c_ = np.floor(u * DA_W / SRC_W).astype(int).clip(0, DA_W - 1)
            m = (z >= 2) & (z <= 60)
            if m.sum() >= 100:
                s = float(np.median(z[m] / np.maximum(d[r_[m], c_[m]], 1e-3)))
                st["da_scale"].append(s); st["da_used"] += 1
                ds = d * s
                blk = ds.reshape(GH, 7, GW, 7).transpose(0, 2, 1, 3).reshape(GH * GW, 49)
                tki = np.repeat(np.arange(GH * GW), 49)
                H2, mn2, md2, _ = hist_rows(tki, blk.reshape(-1), GH * GW)
                hg = has.reshape(GH, GW)                       # 열마다 LiDAR 가 닿은 가장 위 칸 아래만 DA 허용(하늘 제외 — 육안 점검에서 DA 가 하늘을 20–30 m 로 냄)
                top = np.where(hg.any(0), hg.argmax(0), GH)
                below = (np.arange(GH)[:, None] >= top[None, :]).reshape(-1)
                use = (~has) & below & (md2 / s < DA_SKY) & (md2 <= D_HI)
                hist[sl][use] = H2[use]; dmin[sl][use] = mn2[use]; dmed[sl][use] = md2[use]; src[sl][use] = 2
                st["da_tok"] += int(use.sum())
        if len(rp):
            pil = np.concatenate([np.concatenate([rp, np.full((len(rp), 1), zg + h)], 1) for h in PILLAR], 0)
            pid = np.tile(np.arange(len(rp)), len(PILLAR))
            idx2, u2, v2, z2 = project(info, cam, pil)
            if len(idx2):
                tk2 = tok_of(u2, v2)
                o = np.lexsort((z2, tk2))
                first = np.ones(len(o), bool); first[1:] = tk2[o][1:] != tk2[o][:-1]
                sel = o[first]
                j = pid[idx2[sel]]
                dd = rp[j] - ro[j]; uu = dd / np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-6)
                vr_t[sl][tk2[sel]] = (rv[j] * uu).sum(1)
                st["radar_tok"] += int(len(sel))
    # 물체별(채점기 규칙, 키프레임 스윕만)
    g = G["head_gt"][tok]
    ng = kp[(kp[:, 2] > zg + 0.3)]
    kp_r, kv_r, ko_r = radar_points(G["radar"][tok], key_only=True)
    n = len(g["cls"])
    rL = np.full(n, np.nan, np.float32); vR = np.full(n, np.nan, np.float32)
    nl = np.zeros(n, np.int32); nr = np.zeros(n, np.int32)
    for j in range(n):
        b = np.asarray(g["box"][j], np.float64)
        m = T.inbox_mask(ng, b, pad=0.0, use_z=True)
        nl[j] = int(m.sum())
        if m.sum() >= 3:
            q = ng[m, :2]; rL[j] = np.percentile(np.hypot(q[:, 0], q[:, 1]), 5)
        if len(kp_r):
            mr = T.inbox_mask(np.concatenate([kp_r, np.zeros((len(kp_r), 1))], 1), b, pad=T.RADAR_PAD, use_z=False)
            nr[j] = int(mr.sum())
            if mr.sum():
                dd = kp_r[mr] - ko_r[mr]; uu = dd / np.linalg.norm(dd, axis=1, keepdims=True)
                vR[j] = float(np.median((kv_r[mr] * uu).sum(1)))
    if G["mm"] is not None:
        M = G["mm"]
        M["hist"][i] = hist.astype(np.float16); M["dmin"][i] = dmin.astype(np.float16); M["dmed"][i] = dmed.astype(np.float16)
        M["src"][i] = src; M["vr"][i] = vr_t.astype(np.float16)
    st["obj"] = dict(n=n, n_lidar=int(np.isfinite(rL).sum()), n_radar=int(np.isfinite(vR).sum()))
    st["mov_radar_abs"] = np.abs(vR[np.isfinite(vR)]).tolist()
    return i, tok, dict(r_L_near=rL, vr_radar=vR, n_l=nl, n_r=nr), st, (hist, dmin, dmed, src, vr_t) if G["mm"] is None else None


def build_radar_index(infos):
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    nusc = NuScenes(version="v1.0-trainval", dataroot=T.NUSC_ROOT, verbose=False)
    out = {}
    for info in infos:
        R_l2g, t_l2g = T.lidar2global(info)
        smp = nusc.get("sample", info["token"])
        lst = []
        for ch in T.RADARS:
            sd = nusc.get("sample_data", smp["data"][ch])
            key_ts = sd["timestamp"]; first = True
            while sd is not None and (key_ts - sd["timestamp"]) / 1e6 <= RADAR_WIN:
                cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
                ep = nusc.get("ego_pose", sd["ego_pose_token"])
                Rc = Quaternion(cs["rotation"]).rotation_matrix; tc = np.array(cs["translation"])
                Re = Quaternion(ep["rotation"]).rotation_matrix; te = np.array(ep["translation"])
                Rg = Re @ Rc; tg = Re @ tc + te
                R = R_l2g.T @ Rg; t = R_l2g.T @ (tg - t_l2g)
                dt = (info["timestamp"] - sd["timestamp"]) / 1e6 if not first else 0.0   # 키프레임 스윕은 채점기와 같이 위치 보정 없음
                lst.append((os.path.join(T.NUSC_ROOT, sd["filename"]), R, t, dt, first))
                first = False
                sd = nusc.get("sample_data", sd["prev"]) if sd["prev"] else None
        out[info["token"]] = lst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=64)
    ap.add_argument("--lidar_sweeps", type=int, default=0)
    ap.add_argument("--no_da", action="store_true")
    ap.add_argument("--da", default=os.path.join(OUT, "da_train_f16.npy"))
    ap.add_argument("--probe_only", action="store_true", help="메모리 출력만(파일 안 씀): 적중률 비교·그림용")
    a = ap.parse_args()
    t0 = time.time()
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]   # 프로젝트 자체 생성(신뢰 출처)
    head_gt = pickle.load(open(os.path.join(ROOT, "data/vla_teacher/v4h/head_gt_train.pkl"), "rb"))      # 프로젝트 자체 생성(신뢰 출처)
    if a.limit:
        infos = infos[:a.limit]
    N = len(infos)
    radar = build_radar_index(infos)
    print(f"색인 {N} 표본 {time.time() - t0:.0f}s", flush=True)
    da = None
    if not a.no_da:   # 레이더 색인(수 분) 동안 DA 추론이 끝나기를 기다린다(완료 표식 = .done.json)
        while not os.path.exists(a.da.replace(".npy", ".done.json")):
            time.sleep(30)
        da = np.load(a.da, mmap_mode="r")
        meta = json.load(open(a.da.replace(".npy", ".done.json")))
        if meta["tokens"][:N] != [i["token"] for i in infos]:
            raise SystemExit("DA 행 순서 != infos 순서")
    sfx = f"_lim{a.limit}" if a.limit else ""
    mm = None
    os.makedirs(OUT, exist_ok=True)
    if not a.probe_only:
        spec = dict(hist=((N, NTOK, NB), np.float16), dmin=((N, NTOK), np.float16), dmed=((N, NTOK), np.float16),
                    src=((N, NTOK), np.uint8), vr=((N, NTOK), np.float16))
        for k, (shp, dt) in spec.items():
            np.lib.format.open_memmap(os.path.join(OUT, f"tok_train_{k}{sfx}.npy.tmp"), mode="w+", dtype=dt, shape=shp).flush()
        mm = {k: np.load(os.path.join(OUT, f"tok_train_{k}{sfx}.npy.tmp"), mmap_mode="r+") for k in spec}
    state = dict(infos=infos, head_gt=head_gt, radar=radar, da=da, lidar_sweeps=a.lidar_sweeps, mm=mm)
    obj, S, probe = {}, [], {}
    with Pool(a.jobs, initializer=_init, initargs=(state,)) as p:
        for n, (i, tok, o, st, pr) in enumerate(p.imap_unordered(_sample, range(N), chunksize=4)):
            obj[tok] = o; S.append(st)
            if pr is not None:
                probe[i] = pr
            if n % 2000 == 0:
                print(n, f"{time.time() - t0:.0f}s", flush=True)
    sc = np.concatenate([np.asarray(s["da_scale"]) for s in S]) if S else np.zeros(0)
    tot_tok = N * NTOK
    stats = dict(n_samples=N, lidar_sweeps=a.lidar_sweeps, frac_tok_lidar=sum(s["lidar_tok"] for s in S) / tot_tok,
                 frac_tok_da=sum(s["da_tok"] for s in S) / tot_tok, frac_tok_any_depth=sum(s["lidar_tok"] + s["da_tok"] for s in S) / tot_tok,
                 frac_tok_radar=sum(s["radar_tok"] for s in S) / tot_tok,
                 da_images_scaled=int(sum(s["da_used"] for s in S)), da_images_total=N * len(CAMS) if da is not None else 0,
                 da_scale_q=[float(x) for x in np.percentile(sc, [5, 25, 50, 75, 95])] if len(sc) else None,
                 n_obj=int(sum(s["obj"]["n"] for s in S)), frac_obj_lidar=sum(s["obj"]["n_lidar"] for s in S) / max(sum(s["obj"]["n"] for s in S), 1),
                 frac_obj_radar=sum(s["obj"]["n_radar"] for s in S) / max(sum(s["obj"]["n"] for s in S), 1),
                 frac_obj_radar_abs_vr_ge_0p5=float(np.mean(np.concatenate([np.asarray(s["mov_radar_abs"]) for s in S]) >= 0.5)),
                 wall_s=time.time() - t0, bins=dict(n=NB, lo=D_LO, hi=D_HI, spacing="log"), depth="camera z (m)",
                 radar=dict(window_s=RADAR_WIN, pillar_heights=PILLAR, vr="v·u, u = radar origin → point (exist_geom 정의)"),
                 tokens=[i["token"] for i in infos])
    print(json.dumps({k: v for k, v in stats.items() if k != "tokens"}), flush=True)
    if a.probe_only:
        pickle.dump(dict(stats=stats, probe=probe, obj=obj), open(os.path.join(OUT, f"probe{sfx}_sw{a.lidar_sweeps}.pkl"), "wb"), protocol=4)
        return
    for k in mm:
        mm[k].flush()
    del mm
    for k in ("hist", "dmin", "dmed", "src", "vr"):
        os.replace(os.path.join(OUT, f"tok_train_{k}{sfx}.npy.tmp"), os.path.join(OUT, f"tok_train_{k}{sfx}.npy"))
    pickle.dump(obj, open(os.path.join(OUT, f"obj_train{sfx}.pkl"), "wb"), protocol=4)
    json.dump(stats, open(os.path.join(OUT, f"targets_train{sfx}.json"), "w"), indent=1)
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
