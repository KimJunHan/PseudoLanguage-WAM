# 수정(2026-12-04): 센서 감독 교사 v4HS B2D 판 — 새 파일(CPU). nuScenes tools/teacher_v4hs/sensor_targets_v4hs.py(import 만, 무수정)와
#   같은 형식·같은 정의로 Bench2Drive 정답을 만든다. 센서는 교사 SFT 감독 정답으로만 쓰고 어떤 모델의 입력도 아니다(추론 = 카메라만).
"""표본 = data/vla_teacher/v4h_b2d/teacher_gt_b2d_train.jsonl 순서(= head_gt_train.pkl 의 token), train 47,346 만(val 미생성 — 판정에만 쓰임).
좌표 = v4H B2D 머리 정답의 라이다 좌표(+x 오른쪽, +y 전방, z 위, 원점 = LIDAR_TOP). CARLA 자차(x 전방, y 오른쪽) 점 p_c →
  p_l = (y_c, x_c − lidar2ego.x, z_c − lidar2ego.z) (anno LIDAR_TOP lidar2ego; 상자 안 점 수 검사로 확인 — 4 표본 모든 상자에서 다른 축 배치보다 많음).
토큰 = 교사 머리 입력과 같은 현재 프레임 6 캠 × 16 × 32 = 3,072 칸(원본 1600×900 에서 50 × 56.25 px, head_v4h.cam_rays 순서 = calib 순서).
토큰 깊이(카메라 z, m):
  LiDAR(src 1) = 현재 프레임 LIDAR_TOP(.laz, 10 Hz 한 바퀴; CARLA 자차 좌표로 저장됨), 자차 몸체 상자(anno ego_vehicle extent + 여유 0.3 m) 제외,
          칸별 log 간격 32 구간(1–60 m) 비율 + 최솟값 + 중앙값(sensor_targets_v4hs.hist_rows 그대로), 점 ≥ 1.
  깊이 보충(src 2, 가중 0.3) = nuScenes·NAVSIM 의 Depth Anything 자리에 B2D 심 깊이 카메라(camera/depth_*/NNNNN.png). 인코딩 =
          bench2drive/tools/data_collect.py: convert_depth(CARLA RGB 깊이 → m) 를 cv2.imwrite 로 8 비트 저장 = 반올림한 미터(0–255 포화).
          검사(4 표본): LiDAR z 와 차 중앙값 −0.04–0.06 m, |차| 중앙값 0.30 m(반올림 ±0.5). DA 와 같은 규칙: LiDAR 없는 칸만,
          칸 7×7 부표본(원본 화소 중심)의 분포·최솟값·중앙값, 그 열에서 LiDAR 가 닿은 가장 위 칸보다 아래, 중앙값 < 60 m, 0 m(0.5 m 미만) 표본 제외.
          (DA 는 LiDAR 척도 정렬이 필요한 추정값이고, 심 깊이는 같은 양의 측정값이라 척도 정렬이 없다.)
토큰 시선 속도(src 무관, NaN = 없음): radar_prepass_v4hs_b2d.py 산출(현재 + 0.25 s 안 과거 프레임, 자차 운동 보정·시선 앞당김, BEV v·u).
  CARLA 레이더는 앙각이 있어 실제 3D 점을 투영한다(nuScenes 는 높이가 없어 지면 위 기둥 3 점 — 같은 '측정 위치' 규칙의 B2D 판).
  칸마다 카메라 깊이가 가장 가까운 점의 v·u(u = 레이더 원점 → 점, BEV).
물체별(채점기 exist_geom 규칙, 현재 프레임만): r_L_near = 상자 안 비지면 LiDAR 점(z > 지면 + 0.3, 점 ≥ 3) BEV 거리 5 백분위,
  vr_radar = 상자(여유 0.5 m, BEV) 안 현재 프레임 레이더 점 v·u 중앙값. 지면 = 반경 3–20 m 점 z 10 백분위(NAVSIM 판과 같은 이유: 고정 문턱 불가).
출력(data/vla_teacher/v4hs_b2d/): tok_train_{hist,dmin,dmed,src,vr}.npy · obj_train.pkl · targets_train.json (nuScenes 판과 같은 이름·형식)
사용: nice -n 19 python tools/teacher_v4hs_b2d/sensor_targets_v4hs_b2d.py [--limit n] [--jobs 16]"""
import argparse
import gzip
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("tools/teacher_v4hs", "tools/teacher_geometry_sensors"):
    sys.path.insert(0, os.path.join(ROOT, p))
import sensor_targets_v4hs as HS  # noqa: E402  (NB·EDGES·hist_rows·GH·GW 재사용 — import 만)
import tg_common as T  # noqa: E402

SRCJ = os.path.join(ROOT, "data/vla_teacher/v4h_b2d/teacher_gt_b2d_train.jsonl")
GT = os.path.join(ROOT, "data/vla_teacher/v4h_b2d/head_gt_train.pkl")
OUT = os.path.join(ROOT, "data/vla_teacher/v4hs_b2d")
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
DEPTH_DIR = {c: "depth_" + c[4:].lower() for c in CAMS}
GH, GW, NB = HS.GH, HS.GW, HS.NB
SRC_W, SRC_H = 1600.0, 900.0
CW, CH = SRC_W / GW, SRC_H / GH
SUB = 7
D_HI = HS.D_HI
EGO_PAD = 0.3
NTOK = len(CAMS) * GH * GW
_G = {}


def project(calib, p):
    R, t, K = [np.asarray(x, np.float64) for x in calib]
    pc = (p - t) @ R
    z = pc[:, 2]
    ok = z > 0.5
    uv = pc[ok] @ K.T
    u = uv[:, 0] / uv[:, 2]; v = uv[:, 1] / uv[:, 2]
    inb = (u >= 0) & (u < SRC_W) & (v >= 0) & (v < SRC_H)
    return np.where(ok)[0][inb], u[inb], v[inb], z[ok][inb]


def tok_of(u, v):
    return np.floor(v / CH).astype(int).clip(0, GH - 1) * GW + np.floor(u / CW).astype(int).clip(0, GW - 1)


# 7×7 부표본 화소 좌표(칸 안 균등 중심)
_SV = ((np.arange(GH)[:, None] + (np.arange(SUB) + 0.5)[None] / SUB) * CH).reshape(-1).astype(int).clip(0, int(SRC_H) - 1)
_SU = ((np.arange(GW)[:, None] + (np.arange(SUB) + 0.5)[None] / SUB) * CW).reshape(-1).astype(int).clip(0, int(SRC_W) - 1)


def _sample(k):
    import laspy
    from PIL import Image
    tok = _G["toks"][k]
    clip, fr = tok.split("/")
    base = os.path.join(ROOT, "data/bench2drive/v1", clip)
    a = json.load(gzip.open(os.path.join(base, "anno", f"{fr}.json.gz")))
    l2e = np.asarray(a["sensors"]["LIDAR_TOP"]["lidar2ego"], np.float64)
    if np.abs(l2e[:3, :3] - np.eye(3)).max() > 1e-6:
        raise ValueError(f"{tok}: lidar2ego 회전이 단위가 아니다")
    lx, lz = l2e[0, 3], l2e[2, 3]
    L = laspy.read(os.path.join(base, "lidar", f"{fr}.laz"))
    Pc = np.stack([np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)], 1)
    ego = [b for b in a["bounding_boxes"] if b.get("class") == "ego_vehicle"]
    if not ego:
        raise ValueError(f"{tok}: anno 에 ego_vehicle 상자 없음")
    ex, ey = ego[0]["extent"][0], ego[0]["extent"][1]                 # 반길이·반폭(CARLA extent)
    bx, by = ego[0]["bbx_loc"][0], ego[0]["bbx_loc"][1]               # 상자 중심의 자차 원점 기준 위치
    body = (np.abs(Pc[:, 0] - bx) < ex + EGO_PAD) & (np.abs(Pc[:, 1] - by) < ey + EGO_PAD)
    Pc = Pc[~body]
    P = np.stack([Pc[:, 1], Pc[:, 0] - lx, Pc[:, 2] - lz], 1)
    rr = np.hypot(P[:, 0], P[:, 1]); ring = (rr > 3) & (rr < 20)
    zg = float(np.percentile(P[ring, 2], 10)) if ring.sum() > 50 else -lz
    g = _G["gt"][tok]
    hist = np.zeros((NTOK, NB), np.float32); dmin = np.full(NTOK, np.nan, np.float32); dmed = np.full(NTOK, np.nan, np.float32)
    src = np.zeros(NTOK, np.uint8); vr_t = np.full(NTOK, np.nan, np.float32)
    st = dict(lidar_tok=0, dep_tok=0, radar_tok=0, dep_diff=[])
    rd = _G["radar"][tok]
    rp = np.stack([rd["p"][:, 1], rd["p"][:, 0] - lx, rd["p"][:, 2] - lz], 1).astype(np.float64)
    ro = np.stack([rd["o"][:, 1], rd["o"][:, 0] - lx, rd["o"][:, 2] - lz], 1).astype(np.float64)
    rv = rd["vr"].astype(np.float64); rkey = rd["key"]
    for ci, cam in enumerate(CAMS):
        sl = slice(ci * GH * GW, (ci + 1) * GH * GW)
        cal = g["calib"][cam]
        _, u, v, z = project(cal, P)
        tk = tok_of(u, v)
        H, mn, md, cnt = HS.hist_rows(tk, z, GH * GW)
        has = cnt >= 1
        hist[sl][has] = H[has]; dmin[sl][has] = mn[has]; dmed[sl][has] = md[has]; src[sl][has] = 1
        st["lidar_tok"] += int(has.sum())
        D = np.asarray(Image.open(os.path.join(base, "camera", DEPTH_DIR[cam], f"{fr}.png")))
        if D.ndim != 2 or D.shape != (int(SRC_H), int(SRC_W)):
            raise ValueError(f"{tok} {cam}: 깊이 영상 형식 {D.shape}")
        if k % 50 == 0 and len(u):
            m = (z >= 2) & (z <= 60)
            if m.any():
                st["dep_diff"].append(float(np.median(D[v[m].astype(int), u[m].astype(int)] - z[m])))
        blk = D[_SV][:, _SU].astype(np.float64).reshape(GH, SUB, GW, SUB).transpose(0, 2, 1, 3).reshape(GH * GW, SUB * SUB)
        tki = np.repeat(np.arange(GH * GW), SUB * SUB)
        dv = blk.reshape(-1); okd = dv >= 1.0                         # 0 = 0.5 m 미만(반올림) → 제외
        H2, mn2, md2, c2 = HS.hist_rows(tki[okd], dv[okd], GH * GW)
        hg = has.reshape(GH, GW)
        top = np.where(hg.any(0), hg.argmax(0), GH)
        below = (np.arange(GH)[:, None] >= top[None, :]).reshape(-1)
        use = (~has) & below & (c2 >= 1) & (md2 < D_HI)
        hist[sl][use] = H2[use]; dmin[sl][use] = mn2[use]; dmed[sl][use] = md2[use]; src[sl][use] = 2
        st["dep_tok"] += int(use.sum())
        if len(rp):
            idx2, u2, v2, z2 = project(cal, rp)
            if len(idx2):
                tk2 = tok_of(u2, v2)
                o = np.lexsort((z2, tk2))
                first = np.ones(len(o), bool); first[1:] = tk2[o][1:] != tk2[o][:-1]
                sel = o[first]
                j = idx2[sel]
                vr_t[sl][tk2[sel]] = rv[j]
                st["radar_tok"] += int(len(sel))
    ng = P[P[:, 2] > zg + 0.3]
    kr = rp[rkey]; kv = rv[rkey]
    n = len(g["cls"])
    rL = np.full(n, np.nan, np.float32); vR = np.full(n, np.nan, np.float32)
    nl = np.zeros(n, np.int32); nr = np.zeros(n, np.int32)
    for j in range(n):
        b = np.asarray(g["box"][j], np.float64)
        m = T.inbox_mask(ng, b, pad=0.0, use_z=True)
        nl[j] = int(m.sum())
        if m.sum() >= 3:
            q = ng[m, :2]; rL[j] = np.percentile(np.hypot(q[:, 0], q[:, 1]), 5)
        if len(kr):
            mr = T.inbox_mask(kr, b, pad=T.RADAR_PAD, use_z=False)
            nr[j] = int(mr.sum())
            if mr.sum():
                vR[j] = float(np.median(kv[mr]))
    M = _G["mm"]
    M["hist"][k] = hist.astype(np.float16); M["dmin"][k] = dmin.astype(np.float16); M["dmed"][k] = dmed.astype(np.float16)
    M["src"][k] = src; M["vr"][k] = vr_t.astype(np.float16)
    st["obj"] = dict(n=n, n_lidar=int(np.isfinite(rL).sum()), n_radar=int(np.isfinite(vR).sum()))
    st["mov_radar_abs"] = np.abs(vR[np.isfinite(vR)]).tolist()
    st["zg"] = zg
    return k, tok, dict(r_L_near=rL, vr_radar=vR, n_l=nl, n_r=nr), st


def _init(sfx):
    _G["mm"] = {kk: np.load(os.path.join(OUT, f"tok_train_{kk}{sfx}.npy.tmp"), mmap_mode="r+") for kk in ("hist", "dmin", "dmed", "src", "vr")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.jobs > 16:
        raise SystemExit("작업자 ≤ 16(12-04 부하 규칙)")
    t0 = time.time()
    toks = [json.loads(l)["token"] for l in open(SRCJ)]
    if a.limit:
        toks = toks[:a.limit]
    sfx = f"_limit{a.limit}" if a.limit else ""
    gt = pickle.load(open(GT, "rb"))            # 프로젝트 자체 생성(gen_teacher_gt_v4h_b2d.py 산출, 신뢰 출처)
    radar = pickle.load(open(os.path.join(OUT, f"radar_train{sfx}.pkl"), "rb"))   # 프로젝트 자체 생성(radar_prepass_v4hs_b2d.py, 신뢰 출처)
    miss = [t for t in toks if t not in gt or t not in radar]
    if miss:
        raise SystemExit(f"머리 정답·레이더 없는 표본 {len(miss)} (예 {miss[:3]})")
    _G.update(toks=toks, gt=gt, radar=radar)
    N = len(toks)
    os.makedirs(OUT, exist_ok=True)
    spec = dict(hist=((N, NTOK, NB), np.float16), dmin=((N, NTOK), np.float16), dmed=((N, NTOK), np.float16),
                src=((N, NTOK), np.uint8), vr=((N, NTOK), np.float16))
    for kk, (shp, dt) in spec.items():
        np.lib.format.open_memmap(os.path.join(OUT, f"tok_train_{kk}{sfx}.npy.tmp"), mode="w+", dtype=dt, shape=shp).flush()
    obj, S = {}, []
    with Pool(a.jobs, initializer=_init, initargs=(sfx,)) as pool:
        for c, (k, tok, o, st) in enumerate(pool.imap_unordered(_sample, range(N), chunksize=4)):
            obj[tok] = o; S.append(st)
            if (c + 1) % 2000 == 0:
                print(f"  {c + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    for kk in spec:
        os.replace(os.path.join(OUT, f"tok_train_{kk}{sfx}.npy.tmp"), os.path.join(OUT, f"tok_train_{kk}{sfx}.npy"))
    pickle.dump(obj, open(os.path.join(OUT, f"obj_train{sfx}.pkl"), "wb"), protocol=4)
    tot = N * NTOK
    no = max(sum(s["obj"]["n"] for s in S), 1)
    mov = np.concatenate([np.asarray(s["mov_radar_abs"]) for s in S]) if S else np.zeros(0)
    dd = np.asarray([x for s in S for x in s["dep_diff"]])
    stats = dict(n_samples=N, frac_tok_lidar=sum(s["lidar_tok"] for s in S) / tot, frac_tok_simdepth=sum(s["dep_tok"] for s in S) / tot,
                 frac_tok_any_depth=sum(s["lidar_tok"] + s["dep_tok"] for s in S) / tot, frac_tok_radar=sum(s["radar_tok"] for s in S) / tot,
                 n_obj=int(no), frac_obj_lidar=sum(s["obj"]["n_lidar"] for s in S) / no, frac_obj_radar=sum(s["obj"]["n_radar"] for s in S) / no,
                 frac_obj_radar_abs_vr_ge_0p5=float(np.mean(mov >= 0.5)) if len(mov) else None,
                 simdepth_minus_lidar_median_q=[float(x) for x in np.percentile(dd, [5, 50, 95])] if len(dd) else None,
                 ground_z_q=[float(x) for x in np.percentile([s["zg"] for s in S], [5, 50, 95])],
                 wall_s=round(time.time() - t0, 1), bins=dict(n=NB, lo=HS.D_LO, hi=HS.D_HI, spacing="log"), depth="camera z (m)",
                 src2="B2D 심 깊이 카메라(반올림 m) — nuScenes·NAVSIM 의 DA 자리, 같은 영역 규칙·가중 0.3",
                 radar="radar_prepass_v4hs_b2d.py(현재 + 0.25 s, 자차 운동 보정, BEV v·u, 실제 3D 점 투영)", tokens=toks)
    json.dump(stats, open(os.path.join(OUT, f"targets_train{sfx}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({kk: v for kk, v in stats.items() if kk != "tokens"}, ensure_ascii=False), flush=True)
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
