# 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM 판 — 새 파일(CPU). da_depth_v4hs_navsim.py 의 DA 깊이를 LiDAR 로 영상별 척도 정렬해
#   tok_navtrain_* 의 LiDAR 없는 칸(src 0)을 src = 2 로 채운다. 규칙은 nuScenes tools/teacher_v4hs/sensor_targets_v4hs.py(다른 작업자 소유,
#   import·읽기만)의 DA 분기와 같다:
#   척도 s = LiDAR 점 위치(2 ≤ z ≤ 60 m, 점 ≥ 100 개)에서 z_LiDAR / z_DA 의 중앙값(모자라면 그 영상 DA 미사용),
#   칸 7×7 부표본 × s 로 분포·최솟값·중앙값(hist_rows), LiDAR 없는 칸 ∧ 그 열에서 LiDAR 가 닿은 가장 위 칸 이하(하늘 제외)
#   ∧ DA 원값 중앙값 < 60 m ∧ 척도 뒤 중앙값 ≤ 60 m 일 때만 src = 2.
#   LiDAR 칸 판정은 sensor_targets_v4hs_navsim.py 와 같은 투영·자차 몸체 제외로 다시 계산하고 기존 src == 1 과 일치하는지 표본마다 확인한다.
"""입력: data/vla_teacher/v4hs_navsim/da_navtrain_f16.npy(+ .done.json), tok_navtrain_{hist,dmin,dmed,src}.npy, targets_navtrain.json
출력: 같은 tok_navtrain_* 를 제자리 갱신(src 0 → 2 칸만; 다시 돌려도 같은 결과), da_fill_navtrain.json(통계), targets_navtrain.json 'da' 항목 갱신.
사용: python tools/teacher_v4h_navsim/da_fill_v4hs_navsim.py [--limit n] [--jobs 48]"""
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
import sensor_targets_v4hs_navsim as SN  # noqa: E402  (project·EGO 상수·HS·CN 재사용)

CN, HS = SN.CN, SN.HS
GH, GW, NB = SN.GH, SN.GW, SN.NB
DA_H, DA_W = HS.DA_H, HS.DA_W
DA_SKY, D_HI = HS.DA_SKY, HS.D_HI
_G = {}


def _init(state):
    _G.update(state)
    _G["da"] = np.load(state["da_fn"], mmap_mode="r")
    _G["src"] = np.load(state["src_fn"], mmap_mode="r")


def _sample(k):
    tok = _G["toks"][k]; info = _G["by"][tok]
    P = CN.load_pcd_xyz(info["lidar_path"])
    body = (np.abs(P[:, 0] - SN.EGO_C) < SN.EGO_HL + SN.EGO_PAD) & (np.abs(P[:, 1]) < SN.EGO_HW + SN.EGO_PAD)
    Pc = P[~body]
    src_old = np.asarray(_G["src"][k])
    da = np.asarray(_G["da"][k]).astype(np.float64)
    rows = {}   # 칸 번호 → (hist, dmin, dmed)
    st = dict(scale=[], used=0, imgs=0, da_tok=0, mismatch=0)
    for ci, cam in enumerate(CN.CAMS):
        off = ci * GH * GW
        u, v, z = SN.project(info["cams"][cam], Pc)
        tk = (np.floor(v / SN.CH).astype(int).clip(0, GH - 1) * GW + np.floor(u / SN.CW).astype(int).clip(0, GW - 1))
        cnt = np.bincount(tk, minlength=GH * GW)
        has = cnt >= 1
        st["mismatch"] += int((has != (src_old[off:off + GH * GW] == 1)).sum())
        st["imgs"] += 1
        d = da[ci]
        r_ = np.floor(v * DA_H / CN.SRC_H).astype(int).clip(0, DA_H - 1); c_ = np.floor(u * DA_W / CN.SRC_W).astype(int).clip(0, DA_W - 1)
        m = (z >= 2) & (z <= 60)
        if m.sum() < 100:
            continue
        s = float(np.median(z[m] / np.maximum(d[r_[m], c_[m]], 1e-3)))
        st["scale"].append(s); st["used"] += 1
        blk = (d * s).reshape(GH, 7, GW, 7).transpose(0, 2, 1, 3).reshape(GH * GW, 49)
        tki = np.repeat(np.arange(GH * GW), 49)
        H2, mn2, md2, _ = HS.hist_rows(tki, blk.reshape(-1), GH * GW)
        hg = has.reshape(GH, GW)                       # 열마다 LiDAR 가 닿은 가장 위 칸 아래만(하늘 제외 — nuScenes 판과 같은 규칙)
        top = np.where(hg.any(0), hg.argmax(0), GH)
        below = (np.arange(GH)[:, None] >= top[None, :]).reshape(-1)
        use = (~has) & below & (md2 / s < DA_SKY) & (md2 <= D_HI)
        for t in np.nonzero(use)[0]:
            rows[off + int(t)] = (H2[t], mn2[t], md2[t])
        st["da_tok"] += int(use.sum())
    return k, rows, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--out", default=SN.OUT)
    a = ap.parse_args()
    t0 = time.time()
    sfx = f"_limit{a.limit}" if a.limit else ""
    dsfx = f"_lim{a.limit}" if a.limit else ""
    tj = os.path.join(a.out, f"targets_navtrain{sfx}.json")
    T = json.load(open(tj)); toks = T["tokens"]
    done = json.load(open(os.path.join(a.out, f"da_navtrain_f16{dsfx}.done.json")))
    if done["tokens"] != toks or done["cams"] != list(CN.CAMS):
        raise SystemExit("DA 행·캠 순서 != 센서 목표 순서")
    infos = pickle.load(open(CN.NAVTRAIN_PKL, "rb"))["infos"]   # 프로젝트 자체 생성 infos(신뢰 경로)
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
    N = len(toks)
    mm = {k: np.load(os.path.join(a.out, f"tok_navtrain_{k}{sfx}.npy"), mmap_mode="r+") for k in ("hist", "dmin", "dmed", "src")}
    state = dict(toks=toks, by=by, da_fn=os.path.join(a.out, f"da_navtrain_f16{dsfx}.npy"),
                 src_fn=os.path.join(a.out, f"tok_navtrain_src{sfx}.npy"))
    S = dict(scale=[], used=0, imgs=0, da_tok=0, mismatch=0)
    with Pool(a.jobs, initializer=_init, initargs=(state,)) as pool:
        for c, (k, rows, st) in enumerate(pool.imap_unordered(_sample, range(N), chunksize=16)):
            if rows:
                ix = np.fromiter(rows.keys(), int)
                mm["hist"][k, ix] = np.stack([r[0] for r in rows.values()]).astype(np.float16)
                mm["dmin"][k, ix] = np.array([r[1] for r in rows.values()], np.float16)
                mm["dmed"][k, ix] = np.array([r[2] for r in rows.values()], np.float16)
                mm["src"][k, ix] = 2
            S["scale"] += st["scale"]
            for q in ("used", "imgs", "da_tok", "mismatch"):
                S[q] += st[q]
            if (c + 1) % 10000 == 0:
                print(f"  {c + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    for k in mm:
        mm[k].flush()
    if S["mismatch"]:
        raise SystemExit(f"LiDAR 칸 재계산이 기존 src==1 과 {S['mismatch']} 칸 다름 — 원인 진단 필요")
    src = np.load(os.path.join(a.out, f"tok_navtrain_src{sfx}.npy"), mmap_mode="r")
    sub = np.asarray(src[:min(N, 20000)])
    sc = np.asarray(S["scale"])
    st = dict(samples=N, da_images_total=S["imgs"], da_images_scaled=S["used"],
              da_scale_q=[float(x) for x in np.percentile(sc, [5, 25, 50, 75, 95])] if len(sc) else None,
              frac_tok_lidar=float((sub == 1).mean()), frac_tok_da=float((sub == 2).mean()), frac_tok_any=float((sub > 0).mean()),
              da_tok_total=S["da_tok"], lidar_cell_mismatch=S["mismatch"], da_model=done["da_model"], da_sha256=done["da_sha256"],
              rule="nuScenes sensor_targets_v4hs.py DA 분기와 같음(척도 = LiDAR z/DA 중앙값, 점 ≥ 100, 2–60 m; LiDAR 없는 칸·열별 LiDAR 최상단 칸 이하·DA 원값 < 60·척도 뒤 ≤ 60)",
              seconds=round(time.time() - t0, 1))
    json.dump(st, open(os.path.join(a.out, f"da_fill_navtrain{sfx}.json"), "w"), indent=1, ensure_ascii=False)
    T["da"] = f"src 2 채움 — da_fill_navtrain{sfx}.json"
    json.dump(T, open(tj, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
