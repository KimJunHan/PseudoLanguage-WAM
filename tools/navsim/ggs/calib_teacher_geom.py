# 신규(2026-12-01): GGS 교사 Gaussian 보정(docs/ggs_planner_design_20261201.md §3.3). CPU 전용, navtrain 만, 관문 token(chains_ext tune+held 45,210) 제외.
#   교사 거리 오차의 크기를 공분산에, 교사 물체가 실재할 확률을 초기 불투명도에 넣는다. LiDAR 는 쓰지 않는다(GT 상자·GT 지도 답만).
#   산출 calib json(ggs_teacher.validate_calib 형식):
#     sig_r=[a,b], sig_t=[a,b]   교사–GT 최근접 같은 클래스(4 m 문) 잔차의 반경·접선 성분 강건 표준편차(1.4826·MAD)를 거리 구간별로 구해
#                                σ(r) = a + b·r 가중 최소제곱(a ≥ 0.1, b ≥ 0). 문 4 m 로 잘린 분포라 σ 가 약간 작게 나온다(문서에 적음).
#     obj_logit0 (7, 구간)       교사 물체 중 2 m 안에 같은 클래스 GT 가 있는 비율(라플라스 (k+1)/(n+2))의 로짓.
#     sig_fut                    짝(2 m) 이동 물체의 1/2/3 s 교사 미래 위치 오차 RMS 성장 c: rms_k² ≈ rms_0² + (c·k)².
#     z_center, height (7)       GT 상자 중심 z·높이 중앙값(클래스별).
#     map_sig_lat=[div, bnd], map_logit0   교사 차선·경계 횡거리 − GT 답(같은 문법의 GT 정답) 횡거리 강건 표준편차, 1 m 안 일치 비율 로짓.
#     map_sig_long               단면 간격 10 m 의 균등 분산 √(10²/12) = 2.89 m(정의값, 보정 아님).
#   사용: PYTHONPATH=. python tools/navsim/ggs/calib_teacher_geom.py --geom results/ggs_20261201/teacher_geom_navtrain.npz \
#           --out results/ggs_20261201/calib_teacher_geom.json [--stride 4]
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms92_lang"))
import teacher_answers as TA  # noqa: E402

GT_NAMES = ["vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]   # 교사 CLS 순서(car ↔ vehicle)
EDGES = [0.0, 10.0, 20.0, 30.0, 1000.0]
GT_ANS = "/home1/irteam/data-vol1/dl/navsim_v2/teacher/navsim_gt_v2sensor_cb_20261019/teacher_gt_navtrain.jsonl"


def robust_std(x):
    x = np.asarray(x)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def fit_ab(rc, sd, n):
    ok = np.isfinite(sd) & (n >= 30)
    A = np.stack([np.ones(ok.sum()), rc[ok]], 1); w = np.sqrt(n[ok])
    ab = np.linalg.lstsq(A * w[:, None], sd[ok] * w, rcond=None)[0]
    return [max(float(ab[0]), 0.1), max(float(ab[1]), 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--pkl", default=os.path.join(ROOT, "data/infos/navsim_20261019/navsim_navtrain.pkl"))
    ap.add_argument("--chains", default=os.path.join(ROOT, "results/navsim_epdms90_20261123/chains_ext.npz"))
    ap.add_argument("--gt-ans", default=GT_ANS)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    _z = np.load(a.geom)
    gz = {k: _z[k] for k in ("tokens", "obj", "mp")}   # npz 는 접근마다 압축을 푼다 — 한 번만 읽어 둔다
    gidx = {t: i for i, t in enumerate(gz["tokens"].astype(str))}
    excl = set(np.load(a.chains)["tokens"].astype(str))
    infos = pickle.load(open(a.pkl, "rb"))["infos"]          # 프로젝트 자체 info pkl(신뢰 자료)
    sel = [inf for k, inf in enumerate(infos) if inf["token"] not in excl and k % a.stride == 0]
    print(f"보정 표본 {len(sel)} (제외 관문 token {len(excl)}, stride {a.stride})", flush=True)
    # 짝 수집
    rec = []      # (cls, r_T, d, res_r, res_t)
    fut = {k: [] for k in range(4)}
    zc = {c: [] for c in range(7)}; hh = {c: [] for c in range(7)}
    vel_chk = []
    for inf in sel:
        o = gz["obj"][gidx[inf["token"]]]
        # 물체 0 개 프레임은 배열이 (0,) 모양으로 저장돼 있다 — 모양을 맞춘다(표본을 버리지 않음)
        gb, gn = np.asarray(inf["gt_boxes"]).reshape(-1, 7), np.asarray(inf["gt_names"]).reshape(-1).astype(str)
        gf = np.asarray(inf["gt_agent_fut_trajs"], dtype=float).reshape(len(gb), 12, 2)
        gm = np.asarray(inf["gt_agent_fut_masks"]).reshape(len(gb), 12)
        for c, nm in enumerate(GT_NAMES):
            m = gn == nm
            zc[c] += gb[m, 2].tolist(); hh[c] += gb[m, 5].tolist()
        if len(gb) and "gt_velocity" in inf:
            sp = np.linalg.norm(np.asarray(inf["gt_velocity"]).reshape(-1, 2), axis=1)
            mv = (sp > 3) & gm[:, :2].all(1)
            if mv.any():
                vel_chk += (np.linalg.norm(gf[mv, :2].sum(1), axis=1) / sp[mv]).tolist()   # 증분 2 개 합 / 속력 ≈ 1 s 면 증분 0.5 s
        for k in range(8):
            if o[k, 0] < 0.5:
                continue
            c = int(o[k, 1]); p = o[k, 2:4]
            m = np.where(gn == GT_NAMES[c])[0]
            r = float(np.linalg.norm(p))
            if len(m) == 0:
                rec.append((c, r, np.inf, np.nan, np.nan)); continue
            dd = np.linalg.norm(gb[m, :2] - p, axis=1)
            j = m[int(dd.argmin())]; d = float(dd.min())
            u = p / max(r, 1e-3); v = np.array([-u[1], u[0]])
            res = gb[j, :2] - p
            rec.append((c, r, d, float(res @ u), float(res @ v)))
            if d < 2.0 and o[k, 7] == 1:
                fut[0].append(float(np.linalg.norm(res)))
                cum = np.cumsum(gf[j], 0)
                for s in (1, 2, 3):
                    f = o[k, 9 + 2 * (s - 1): 11 + 2 * (s - 1)]
                    if np.isfinite(f).all() and gm[j, :2 * s].all():
                        fut[s].append(float(np.linalg.norm(gb[j, :2] + cum[2 * s - 1] - (p + f))))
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
    sig_fut = math.sqrt(np.mean(cs) / 2.0) if cs else 0.5     # 축당
    # 지도: 교사 vs GT 답(같은 문법)
    want = {inf["token"] for inf in sel}
    cb = TA.NT.configure(os.path.join(TA.CB_DIR, "navsim_action_codebook.npz"), os.path.join(TA.CB_DIR, "navsim_intent_thresholds.json"))
    mres = {0: [], 1: []}; mhit = {0: [0, 0], 1: [0, 0]}
    ngt = 0
    for line in open(a.gt_ans):
        i = line.find('"token": "'); tok = line[i + 10:i + 26]
        if tok not in want:
            continue
        dct = json.loads(line)
        parsed, _ = TA.NT.parse_answer(dct["answer"])
        _, mg, _, _, _ = TA.encode(parsed, cb)
        mt = gz["mp"][gidx[tok]]
        ngt += 1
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
                 range_edges=EDGES, obj_logit0=logit.tolist(), map_sig_lat=map_sig, map_sig_long=10.0 / math.sqrt(12.0), map_logit0=map_lg)
    diag = dict(n_tokens=len(sel), n_teacher_obj=len(R), prec2m=float((d < 2).mean()), prec4m=float((d < 4).mean()),
                bin_n=nb.tolist(), bin_sd_r=sdr.tolist(), bin_sd_t=sdt.tolist(), fut_rms=rms, fut_n=[len(fut[k]) for k in range(4)],
                obj_cnt=cnt.tolist(), map_n=[len(mres[0]), len(mres[1])], map_hit=mhit, n_gt_ans=ngt,
                gt_fut_increment_check_median=float(np.median(vel_chk)) if vel_chk else None, seconds=time.time() - t0)
    json.dump(dict(calib=calib, diag=diag, note="navtrain, 관문 token 제외, LiDAR 미사용"), open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(calib=calib, diag=diag), ensure_ascii=False, indent=1), "\nCALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
