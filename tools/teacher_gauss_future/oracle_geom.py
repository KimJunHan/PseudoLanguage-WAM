# 신규(2026-12-02 19시, 사용자 "교사 정확도와 관문 상한 관계"): GT 를 흐려 만든 '오라클 교사' 기하 npz — 실제 교사 npz 와 같은 키·형식.
#   P1/P3 가 TGF_TEACHER_GEOM / TGF_TEACHER_CALIB 만 바꿔 같은 코드로 돈다(교체 가능성 시험 겸 정확도–상한 곡선용). 진단 전용, 판정 아님.
#   표본마다 GT 물체(교사 10 클래스) 중 라이다 원점 거리 순 8 개, 재현율 r 로 칸을 남기고(난수), 위치 잡음 σ_p, 속도 잡음 σ_v,
#   1/2/3 s 변위 = GT 미래(누적) + 위치 잡음 + 속도 잡음·t. 확신도 1, 방위 미상(등방). 지도 답은 실제 교사 값 그대로 복사.
#   보정 json: 실제 교사 보정 복사 후 sig_r = sig_t = [σ_p, 0], sig_fut = max(σ_v, 0.1).
import json, pickle, sys
import numpy as np

SRC = "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz"
CALIB = "results/ggs_nusc_20261201/calib_teacher_geom_nusc.json"


def build(infos_pkl, sig_p, sig_v, recall, out_npz, out_calib, seed=0):
    rng = np.random.default_rng(seed)
    g = dict(np.load(SRC, allow_pickle=True)); det = json.loads(str(g["meta"]))["det_classes"]
    pos = {t: i for i, t in enumerate(g["tokens"])}
    infos = pickle.load(open(infos_pkl, "rb"))["infos"]   # 프로젝트 내부 info pkl(신뢰 가능)
    n = len(infos)
    obj = np.zeros((n, 8, 13), np.float32); ov = np.zeros((n, 8), bool); cls = np.full((n, 8), -1, np.int8)
    vel = np.zeros((n, 8, 2), np.float32)
    for i, x in enumerate(infos):
        nm = x["gt_names"]; keep = np.array([c in det for c in nm], bool)
        if not keep.any():
            continue
        b = x["gt_boxes"][keep]; v = np.nan_to_num(x["gt_velocity"][keep]); f = np.cumsum(x["gt_agent_fut_trajs"][keep], 1)
        fm = x["gt_agent_fut_masks"][keep]; c = np.array([det.index(s) for s in nm[keep]])
        o = np.argsort(np.linalg.norm(b[:, :2], axis=1))[:8]
        o = o[rng.uniform(size=len(o)) < recall]
        m = len(o)
        if m == 0:
            continue
        xy = b[o, :2] + rng.normal(0, sig_p, (m, 2)) if sig_p > 0 else b[o, :2]
        vv = v[o] + rng.normal(0, sig_v, (m, 2)) if sig_v > 0 else v[o]
        obj[i, :m, 0:2] = xy; obj[i, :m, 2] = b[o, 4]; obj[i, :m, 3] = b[o, 3]; obj[i, :m, 6] = np.linalg.norm(vv, axis=1)
        for s in (1, 2, 3):
            gtd = np.where(fm[o, 2 * s - 1:2 * s].all(1)[:, None], f[o, 2 * s - 1], v[o] * s)
            obj[i, :m, 5 + 2 * s:7 + 2 * s] = gtd + (xy - b[o, :2]) + (vv - v[o]) * s
        ov[i, :m] = True; cls[i, :m] = c[o]; vel[i, :m] = vv
    rows = np.array([pos[x["token"]] for x in infos])
    meta = json.loads(str(g["meta"])); meta["oracle"] = dict(sig_p=sig_p, sig_v=sig_v, recall=recall, seed=seed, src=infos_pkl)
    np.savez(out_npz, tokens=np.array([x["token"] for x in infos]), obj=obj, obj_valid=ov, map=g["map"][rows], map_valid=g["map_valid"][rows],
             obj_conf=ov.astype(np.float32), obj_conf_table=ov.astype(np.float32), obj_vel=vel, obj_vel_bidir=vel, obj_vel_notrack=vel,
             obj_vel_text=vel, obj_xy_cal=obj[..., 0:2].copy(), obj_track_npts=np.ones((n, 8), np.float32), obj_cls=cls,
             obj_oof=np.ones(n, bool), meta=json.dumps(meta))
    c = json.load(open(CALIB)); c["calib"]["sig_r"] = [max(sig_p, 0.05), 0.0]; c["calib"]["sig_t"] = [max(sig_p, 0.05), 0.0]
    c["calib"]["sig_fut"] = max(sig_v, 0.1); c["oracle"] = meta["oracle"]
    json.dump(c, open(out_calib, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    build(a[0], float(a[1]), float(a[2]), float(a[3]), a[4], a[5])
