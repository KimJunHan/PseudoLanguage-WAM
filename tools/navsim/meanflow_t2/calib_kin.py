# 신규(2026-12-01): MeanFlow T2+운동학 손실(문서 docs/teacher_linked_splat_meanflow_20261201.md §10) — 운동학 손실 문턱을 navtrain 정답에서 고정.
#   학습 전에 한 번 실행. 정답(사람 궤적)의 2 Hz 차분 기반 신호 분포를 보고 손실 식(plan_meanflow_t2.kin_terms)과 같은 식으로 문턱을 잡는다.
#   문턱 = 공식 EPDMS 승차감 한계(navsim comfort, 아래 LIM)와 정답 99 백분위 중 큰 값 → 정답은 거의 벌점 0.
import json
import pickle
import sys

import numpy as np

LIM = dict(lon_acc_max=2.40, lon_acc_min=-4.05, lat_acc=4.89, jerk=8.37, yaw_rate=0.95)


def kin_np(cum, v0, a0, dt=0.5):
    """cum (N,8,2) 누적 위치(ego, 원점 = 현재), v0·a0 (N,2) → 신호 dict (N,·). plan_meanflow_t2.kin_terms 와 같은 식(numpy)."""
    p = np.concatenate([np.zeros_like(cum[:, :1]), cum], 1)
    v = np.diff(p, axis=1) / dt                                   # (N,8,2) 구간 평균 속도(시각 (i+½)dt)
    v_start = v0 + 0.5 * dt * a0                                  # 첫 구간 평균 속도의 등가속 외삽(시각 ½dt)
    vv = np.concatenate([v0[:, None], v], 1)                      # 시각 0, ½, 3/2, …
    tt = np.r_[0.0, (np.arange(8) + 0.5) * dt]
    a = np.diff(vv, axis=1) / np.diff(tt)[None, :, None]          # (N,8,2)
    aa = np.concatenate([a0[:, None], a], 1)
    ta = np.r_[0.0, 0.5 * (tt[1:] + tt[:-1])]
    j = np.diff(aa, axis=1) / np.diff(ta)[None, :, None]          # (N,8,2)
    sp = np.linalg.norm(v, axis=-1)
    hd = v / np.maximum(sp, 0.5)[..., None]                       # 저속에서는 방향 불안정 → 크기 0.5 m/s 로 나눔(분모 하한)
    lon = (a * hd).sum(-1); lat = a[..., 0] * hd[..., 1] * -1 + a[..., 1] * hd[..., 0]
    ang = np.arctan2(v[..., 1], v[..., 0]) * (sp > 1.0)
    yaw = np.diff(np.concatenate([np.zeros_like(ang[:, :1]), ang], 1), axis=1) / dt
    return dict(dv_start=np.linalg.norm(v[:, 0] - v_start, axis=-1), lon=lon, lat=np.abs(lat), jerk=np.linalg.norm(j, axis=-1),
                yaw=np.abs(yaw))


def main(out):
    d = pickle.load(open("data/infos/navsim_20261019/navsim_navtrain.pkl", "rb"))
    inf = [i for i in d["infos"] if i["is_eval_frame"]]
    m = np.array([np.asarray(i["gt_ego_fut_masks"]).reshape(-1)[:8].all() for i in inf])
    es = np.array([i["ego_status"] for i in inf], np.float64)
    ok = m & np.isfinite(es).all(1)
    cum = np.array([np.asarray(i["gt_ego_fut_trajs"], np.float64)[:8] for i in inf])[ok].cumsum(1)
    s = kin_np(cum, es[ok, :2], es[ok, 2:4])
    q = {k: dict(p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), p99=float(np.percentile(v, 99))) for k, v in s.items()}
    lo = float(np.percentile(s["lon"], 1))
    thr = dict(dv_start=q["dv_start"]["p99"], lon_max=max(LIM["lon_acc_max"], q["lon"]["p99"]), lon_min=min(LIM["lon_acc_min"], lo),
               lat=max(LIM["lat_acc"], q["lat"]["p99"]), jerk=max(LIM["jerk"], q["jerk"]["p99"]), yaw=max(LIM["yaw_rate"], q["yaw"]["p99"]))
    viol = ((s["dv_start"] > thr["dv_start"]) | (s["lon"] > thr["lon_max"]).any(1) | (s["lon"] < thr["lon_min"]).any(1)
            | (s["lat"] > thr["lat"]).any(1) | (s["jerk"] > thr["jerk"]).any(1) | (s["yaw"] > thr["yaw"]).any(1))
    res = dict(n=int(ok.sum()), n_eval=len(inf), quantiles=q, lon_p1=lo, thr=thr, gt_violation_rate=float(viol.mean()))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
