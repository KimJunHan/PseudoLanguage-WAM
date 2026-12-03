# 수정(2026-12-03): 센서 감독 교사 v4HS NAVSIM 판 — 새 파일(CPU). nuScenes tools/teacher_v4hs/sensor_targets_v4hs.py(다른 작업자 소유, import·읽기만)와
#   같은 형식·같은 정의로 NAVSIM(OpenScene navtrain) 정답을 만든다. 센서는 교사 SFT 감독 정답으로만 쓰고 어떤 모델 입력도 아니다.
"""표본 = head_gt_navtrain.pkl 의 token(= v4 NAVSIM SFT 4 파일 전부), 행 순서 = 정렬된 token(targets_navtrain.json 'tokens').
토큰 = 교사 머리 입력과 같은 현재 프레임 전방 3 캠(CAM_L0·F0·R0) × 16 × 32 = 1,536 칸(448×896 직접 resize의 28 px 칸 → 원본 1920×1080 에서
  60 × 67.5 px, 캠 순서 → 행 우선 = head_v4h_navsim.cam_rays 순서).
토큰 깊이(카메라 z, m): MergedPointCloud(OpenScene 병합 LiDAR, 라이다 프레임), 자차 몸체 상자 제외(Pacifica 5.176×2.297 m, 중심 = 원점 전방 1.461 m,
  여유 0.3 m), 투영 z > 0.5 → 칸별 log 간격 32 구간(1–60 m) 비율 + 최솟값 + 중앙값(nuScenes 판 hist_rows 그대로), 점 ≥ 1 이면 src = 1.
  DA(Depth Anything V2) 칸(src = 2)은 GPU 추론이 필요해 이 파일에서 만들지 않는다(GPU0 비움 지시) — nuScenes 판과 같은 규칙(LiDAR 없는 칸만,
  영상별 척도 = LiDAR 점 위치 z_LiDAR/z_DA 중앙값)으로 나중에 채울 수 있게 src 0 칸을 남긴다.
토큰 시선 속도: NAVSIM 은 레이더가 없다 → vr 전부 NaN(감독 없음). 속도 감독은 머리 정답의 주석 속도만.
물체별(nuScenes 판과 같은 규칙): r_L_near = 상자 안 비지면 LiDAR 점(z > 지면 + 0.3, 점 ≥ 3) BEV 거리 5 백분위(라이다 원점 기준 — 교사 프레임 회전과 무관),
  vr_radar = NaN(레이더 없음). 지면 높이 = 반경 3–20 m 점 z 의 10 백분위(NAVSIM 원점 = 뒤차축, 실측 ≈ −0.35 m; nuScenes 판의 고정 문턱
  z < −1.0 은 라이다 높이 기준이라 옮길 수 없다).
출력(data/vla_teacher/v4hs_navsim/): tok_navtrain_{hist (N,1536,32) f16, dmin/dmed (N,1536) f16, src (N,1536) u1, vr (N,1536) f16}.npy,
  obj_navtrain.pkl {token: dict(r_L_near, vr_radar, n_l, n_r)}, targets_navtrain.json(tokens·통계)
사용: python tools/teacher_v4h_navsim/sensor_targets_v4hs_navsim.py [--limit n] [--jobs 48]"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4hs"))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geometry_sensors"))
import common_v4_navsim as CN  # noqa: E402
import sensor_targets_v4hs as HS  # noqa: E402  (NB·EDGES·hist_rows 재사용 — import 만)
import tg_common as T  # noqa: E402

OUT = os.path.join(ROOT, "data/vla_teacher/v4hs_navsim")
GH, GW = HS.GH, HS.GW
CW, CH = CN.SRC_W / GW, CN.SRC_H / GH
NB = HS.NB
NTOK = len(CN.CAMS) * GH * GW
EGO_C, EGO_HL, EGO_HW, EGO_PAD = 1.461, 5.176 / 2, 2.297 / 2, 0.3
_G = {}


def project(cm, p):
    R = np.asarray(cm["sensor2lidar_rotation"], float); t = np.asarray(cm["sensor2lidar_translation"], float)
    K = np.asarray(cm["cam_intrinsic"], float)
    pc = (p - t) @ R
    z = pc[:, 2]
    ok = z > 0.5
    uv = pc[ok] @ K.T
    u = uv[:, 0] / uv[:, 2]; v = uv[:, 1] / uv[:, 2]
    inb = (u >= 0) & (u < CN.SRC_W) & (v >= 0) & (v < CN.SRC_H)
    return u[inb], v[inb], z[ok][inb]


def _sample(k):
    tok = _G["toks"][k]; info = _G["by"][tok]
    P = CN.load_pcd_xyz(info["lidar_path"])
    body = (np.abs(P[:, 0] - EGO_C) < EGO_HL + EGO_PAD) & (np.abs(P[:, 1]) < EGO_HW + EGO_PAD)
    Pc = P[~body]
    rr = np.hypot(Pc[:, 0], Pc[:, 1]); ring = (rr > 3) & (rr < 20)
    zg = float(np.percentile(Pc[ring, 2], 10)) if ring.sum() > 50 else -0.35
    hist = np.zeros((NTOK, NB), np.float32); dmin = np.full(NTOK, np.nan, np.float32); dmed = np.full(NTOK, np.nan, np.float32)
    src = np.zeros(NTOK, np.uint8)
    for ci, cam in enumerate(CN.CAMS):
        sl = slice(ci * GH * GW, (ci + 1) * GH * GW)
        u, v, z = project(info["cams"][cam], Pc)
        tk = (np.floor(v / CH).astype(int).clip(0, GH - 1) * GW + np.floor(u / CW).astype(int).clip(0, GW - 1))
        H, mn, md, cnt = HS.hist_rows(tk, z, GH * GW)
        has = cnt >= 1
        hist[sl][has] = H[has]; dmin[sl][has] = mn[has]; dmed[sl][has] = md[has]; src[sl][has] = 1
    g = _G["gt"][tok]
    bl = np.asarray(info["gt_boxes"], np.float64).reshape(-1, 7)[g["box_index"]]     # 라이다 프레임 상자(머리 GT 와 같은 순서)
    ng = Pc[Pc[:, 2] > zg + 0.3]
    n = len(bl)
    rL = np.full(n, np.nan, np.float32); nl = np.zeros(n, np.int32)
    for j in range(n):
        m = T.inbox_mask(ng, bl[j], pad=0.0, use_z=True)
        nl[j] = int(m.sum())
        if m.sum() >= 3:
            q = ng[m, :2]; rL[j] = np.percentile(np.hypot(q[:, 0], q[:, 1]), 5)
    obj = dict(r_L_near=rL, vr_radar=np.full(n, np.nan, np.float32), n_l=nl, n_r=np.zeros(n, np.int32))
    return k, tok, (hist.astype(np.float16), dmin.astype(np.float16), dmed.astype(np.float16), src), obj, zg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    t0 = time.time()
    gt = pickle.load(open(os.path.join(CN.OUT_DIR, "head_gt_navtrain.pkl"), "rb"))   # 자체 생성 파일(신뢰 경로)
    toks = sorted(gt)[:a.limit] if a.limit else sorted(gt)
    infos = pickle.load(open(CN.NAVTRAIN_PKL, "rb"))["infos"]   # 프로젝트 자체 생성 infos(신뢰 경로)
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
    _G.update(by=by, gt=gt, toks=toks)
    N = len(toks); sfx = f"_limit{a.limit}" if a.limit else ""
    os.makedirs(a.out, exist_ok=True)
    spec = dict(hist=((N, NTOK, NB), np.float16), dmin=((N, NTOK), np.float16), dmed=((N, NTOK), np.float16),
                src=((N, NTOK), np.uint8), vr=((N, NTOK), np.float16))
    mm = {k: np.lib.format.open_memmap(os.path.join(a.out, f"tok_navtrain_{k}{sfx}.npy.tmp"), mode="w+", dtype=dt, shape=shp)
          for k, (shp, dt) in spec.items()}
    mm["vr"][:] = np.nan
    obj, zgs = {}, []
    with Pool(a.jobs) as pool:
        for c, (k, tok, arr, o, zg) in enumerate(pool.imap_unordered(_sample, range(N), chunksize=16)):
            mm["hist"][k], mm["dmin"][k], mm["dmed"][k], mm["src"][k] = arr
            obj[tok] = o; zgs.append(zg)
            if (c + 1) % 10000 == 0:
                print(f"  {c + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    for k in spec:
        mm[k].flush(); del mm[k]
        os.replace(os.path.join(a.out, f"tok_navtrain_{k}{sfx}.npy.tmp"), os.path.join(a.out, f"tok_navtrain_{k}{sfx}.npy"))
    pickle.dump(obj, open(os.path.join(a.out, f"obj_navtrain{sfx}.pkl"), "wb"), protocol=4)
    src = np.load(os.path.join(a.out, f"tok_navtrain_src{sfx}.npy"), mmap_mode="r")
    rl = np.concatenate([obj[t]["r_L_near"] for t in toks])   # token 순서로(imap_unordered 완료 순서 아님)
    rn = np.concatenate([gt[t]["r_near"] for t in toks])
    st = dict(samples=N, tokens=toks, ntok=NTOK, nb=NB, lidar_tok_frac=float((np.asarray(src[:20000]) == 1).mean()),
              ground_z=dict(p5=float(np.percentile(zgs, 5)), med=float(np.median(zgs)), p95=float(np.percentile(zgs, 95))),
              obj=dict(n=int(len(rl)), with_lidar=int(np.isfinite(rl).sum()),
                       r_near_minus_rL_median=float(np.nanmedian(rn - rl))),
              radar="없음(NAVSIM) — vr 전부 NaN, 물체 vr_radar NaN", da="미생성(GPU 필요) — src 0 칸", seconds=round(time.time() - t0, 1))
    json.dump(st, open(os.path.join(a.out, f"targets_navtrain{sfx}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in st.items() if k != "tokens"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
