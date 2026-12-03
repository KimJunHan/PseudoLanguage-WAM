# 수정(2026-12-03): (대체됨 → sensor_targets_v4hs_navsim.py, nuScenes v4HS 형식) 교사 v4HS NAVSIM 판 센서 감독 정답 첫 판 — 새 파일, CPU 전용. 조정자 지시(23시대): nuScenes v4HS(= v4H + SFT 때만
#   센서 감독 손실)와 같은 형식의 NAVSIM 정답을 준비. 센서는 감독 정답으로만 쓰고 어떤 모델 입력에도 넣지 않는다.
"""표본 = v4 NAVSIM SFT 4 파일의 token 전부(head_gt_navtrain.pkl 과 같은 집합). 원천 = OpenScene MergedPointCloud(라이다 프레임).
(1) 토큰 깊이: 현재 프레임 전방 3 캠(L0·F0·R0, 교사 입력 순서) × 16 × 32 격자(448×896 입력의 28×28 화소 칸 = Qwen 병합 토큰 1 개) =
    1,536 칸마다 그 칸에 투영되는 LiDAR 점의 카메라 깊이(z, m) 중앙값·최솟값·점 수. 점 없음 = NaN(감독 제외).
    칸 대응: 원본 1920×1080 화소 (u, v) → (u·896/1920, v·448/1080) → (행, 열) = (⌊v'/28⌋, ⌊u'/28⌋) (직접 resize, 자르기 없음 = 교사 입력과 같은 기하).
    토큰 순서 = 머리 입력(현재 프레임 영상 토큰)과 같음: 캠 순서 → 행 우선.
(2) 물체 LiDAR 거리: head_gt_navtrain.pkl 의 각 GT(같은 순서)에 대해 상자 안 점의 BEV 거리 5 백분위(= nuScenes 판정의 'r_near vs LiDAR 5 백분위'
    정의)·중앙값. 점은 머리 GT 조건상 ≥ 1.
(3) 속도: NAVSIM 은 레이더가 없다 → 센서 속도 정답 없음(머리 정답의 주석 속도만; v4 설계 §4).
Depth Anything V2 metric 깊이는 GPU 추론이라 이 파일에 없다(GPU0 비움 지시) — 같은 토큰 격자 형식으로 따로 만든다.
출력 data/vla_teacher/v4h_navsim/sensor_lidar_tokens.npz (tokens, depth_med/depth_min float16 (N,1536), count uint16 (N,1536)),
     sensor_obj_lidar.pkl {token: dict(r_p5, r_med (n,) float32)}, sensor_stats.json"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_v4_navsim as CN  # noqa: E402

GH, GW, CELL, IW, IH = 16, 32, 28, 896, 448
NT = len(CN.CAMS) * GH * GW
_G = {}


def token_depth(info, P):
    med = np.full(NT, np.nan, np.float32); mn = np.full(NT, np.nan, np.float32); cnt = np.zeros(NT, np.int64)
    for ci, c in enumerate(CN.CAMS):
        cm = info["cams"][c]
        R = np.asarray(cm["sensor2lidar_rotation"], np.float64); t = np.asarray(cm["sensor2lidar_translation"], np.float64)
        K = np.asarray(cm["cam_intrinsic"], np.float64)
        pc = (P - t) @ R
        z = pc[:, 2]
        ok = z > 0.1
        pc, z = pc[ok], z[ok]
        uv = (pc @ K.T)[:, :2] / z[:, None]
        ins = (uv[:, 0] >= 0) & (uv[:, 0] < CN.SRC_W) & (uv[:, 1] >= 0) & (uv[:, 1] < CN.SRC_H)
        uv, z = uv[ins], z[ins]
        col = np.minimum((uv[:, 0] * IW / CN.SRC_W // CELL).astype(np.int64), GW - 1)
        row = np.minimum((uv[:, 1] * IH / CN.SRC_H // CELL).astype(np.int64), GH - 1)
        cell = ci * GH * GW + row * GW + col
        o = np.lexsort((z, cell)); cell, z = cell[o], z[o]
        u, st, n = np.unique(cell, return_index=True, return_counts=True)
        med[u] = z[st + (n - 1) // 2] * 0.5 + z[st + n // 2] * 0.5
        mn[u] = z[st]; cnt[u] = n
    return med, mn, cnt


def obj_lidar(P, boxes):
    """boxes (m,7 라이다 프레임) → 상자 안 점 BEV 거리 5 백분위·중앙값(점 없음 = NaN)."""
    p5 = np.full(len(boxes), np.nan, np.float32); md = np.full(len(boxes), np.nan, np.float32)
    for j, b in enumerate(boxes):
        d = P - b[:3]
        m = (np.abs(d[:, 0]) <= b[3] + b[4]) & (np.abs(d[:, 1]) <= b[3] + b[4])
        d, Q = d[m], P[m]
        c, s = np.cos(b[6]), np.sin(b[6])
        u = d[:, 0] * c + d[:, 1] * s; w = -d[:, 0] * s + d[:, 1] * c
        inb = (np.abs(u) <= b[3] / 2) & (np.abs(w) <= b[4] / 2) & (np.abs(d[:, 2]) <= b[5] / 2)
        if inb.any():
            r = np.hypot(Q[inb, 0], Q[inb, 1])
            p5[j] = np.percentile(r, 5); md[j] = np.median(r)
    return p5, md


def build(token):
    info = _G["by"][token]
    P = CN.load_pcd_xyz(info["lidar_path"])
    med, mn, cnt = token_depth(info, P)
    g = _G["gt"][token]
    bl = np.asarray(info["gt_boxes"], np.float64).reshape(-1, 7)[g["box_index"]]
    p5, md = obj_lidar(P, bl)
    return token, med, mn, cnt, p5, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out_dir", default=CN.OUT_DIR)
    a = ap.parse_args()
    t0 = time.time()
    gt = pickle.load(open(os.path.join(CN.OUT_DIR, "head_gt_navtrain.pkl"), "rb"))   # 자체 생성 파일(신뢰 경로)
    toks = sorted(gt)[:a.limit] if a.limit else sorted(gt)
    infos = pickle.load(open(CN.NAVTRAIN_PKL, "rb"))["infos"]   # 프로젝트 자체 생성 infos(신뢰 경로)
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
    _G.update(by=by, gt=gt)
    N = len(toks)
    D = np.full((N, NT), np.nan, np.float16); Dm = np.full((N, NT), np.nan, np.float16); C = np.zeros((N, NT), np.uint16)
    pos = {t: k for k, t in enumerate(toks)}
    obj = {}
    with Pool(a.workers) as pool:
        for k, (t, med, mn, cnt, p5, md) in enumerate(pool.imap_unordered(build, toks, chunksize=32)):
            i = pos[t]; D[i] = med; Dm[i] = mn; C[i] = np.minimum(cnt, 65535)
            obj[t] = dict(r_p5=p5, r_med=md)
            if (k + 1) % 10000 == 0:
                print(f"  {k + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    sfx = f"_limit{a.limit}" if a.limit else ""
    np.savez(os.path.join(a.out_dir, f"sensor_lidar_tokens{sfx}.npz"), tokens=np.array(toks), depth_med=D, depth_min=Dm, count=C,
             cams=np.array(CN.CAMS), grid=np.array([GH, GW]))
    pickle.dump(obj, open(os.path.join(a.out_dir, f"sensor_obj_lidar{sfx}.pkl"), "wb"), protocol=4)
    cov = (C > 0).mean(1)
    allp5 = np.concatenate([obj[t]["r_p5"] for t in toks]); allrc = np.concatenate([gt[t]["r_c"] for t in toks])
    st = dict(samples=N, tokens_per_sample=NT, token_coverage_mean=float(cov.mean()), token_coverage_p10=float(np.percentile(cov, 10)),
              depth_med_median=float(np.nanmedian(D.astype(np.float32))), obj_n=int(len(allp5)), obj_lidar_nan=int(np.isnan(allp5).sum()),
              obj_rc_minus_p5_median=float(np.nanmedian(allrc - allp5)), velocity="NAVSIM 레이더 없음 → 주석 속도만(머리 정답 vel)",
              seconds=round(time.time() - t0, 1))
    json.dump(st, open(os.path.join(a.out_dir, f"sensor_stats{sfx}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
