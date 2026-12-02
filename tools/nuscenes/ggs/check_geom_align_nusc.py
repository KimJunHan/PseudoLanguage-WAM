# 신규(2026-12-01): GGS-N 교사 기하 좌표 검증(CPU) — docs/ggs_nusc_b2d_prep_20261201.md §2.
#   (1) 두 빌드(교사 답 직접 / 구 npz data/nuscenes/laq_cache/geom/teacher_geom.npz 바꿔 끼움)가 같은 값인지(구 npz 출처·좌표계 확인).
#   (2) 교사 물체 ↔ GT 상자(info pkl, 라이다 프레임) 정렬: 후보 변환 4 개(맞는 것 = 라이다→GGS 회전)를 GT 에 적용해 같은 GGS 클래스 최근접 거리 비교.
#   (3) 진행 방위: 이동 GT(속력 > 2 m/s)와 짝(2 m)인 교사 물체의 방위 각 차(GT 속도 방향 기준).
#   (4) 미래 변위: 짝 이동 물체의 교사 1/2/3 s 누적 변위 vs GT(gt_agent_fut_trajs 0.5 s 증분 누적) 오차.
#   (5) 자차 계획 궤적을 같은 회전으로 옮기면 전방 = +x 인지(계획 프레임 정합).
#   (6) 지도: 교사 차선·경계 횡거리 vs GT 정답 답(data/vla_teacher/v2/teacher_gt_train.jsonl, 같은 문법) 부호·크기.
#   GT 는 검증에만 쓴다(학습 입력 아님). val 안 씀.
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/check_geom_align_nusc.py --geom results/ggs_nusc_20261201/teacher_geom_nusc_train.npz \
#           --geom2 results/ggs_nusc_20261201/teacher_geom_nusc_train_fromgeom.npz --out results/ggs_nusc_20261201/geom_align_check.json
import argparse
import json
import os
import pickle  # 프로젝트 자체 info pkl(신뢰 자료)만 읽는다
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
sys.path.insert(0, os.path.dirname(__file__))
import common_v2 as C  # noqa: E402
from build_teacher_geom_nusc import TO_GGS, encode  # noqa: E402

CANDS = {
    "lidar→GGS 회전 (x=y_l, y=-x_l) [채택]": lambda x, y: (y, -x),
    "변환 없음 (x=x_l, y=y_l)": lambda x, y: (x, y),
    "반대 회전 (x=-y_l, y=x_l)": lambda x, y: (-y, x),
    "y 뒤집힘 (x=y_l, y=x_l)": lambda x, y: (y, x),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True); ap.add_argument("--geom2", default=None)
    ap.add_argument("--pkl", default=os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"))
    ap.add_argument("--gt-ans", default=os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_train.jsonl"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.geom)
    toks = z["tokens"].astype(str); OBJ, MP = z["obj"], z["mp"]
    gi = {t: i for i, t in enumerate(toks)}
    rep = {}
    if a.geom2:
        z2 = np.load(a.geom2)
        assert (z2["tokens"].astype(str) == toks).all()
        o1, o2 = OBJ.astype(np.float64), z2["obj"].astype(np.float64)
        both = np.isfinite(o1) & np.isfinite(o2)
        rep["two_builds"] = dict(nan_pattern_equal=bool((np.isfinite(o1) == np.isfinite(o2)).all()),
                                 obj_max_abs_diff=float(np.abs(o1[both] - o2[both]).max()),
                                 mp_max_abs_diff=float(np.nanmax(np.abs(MP.astype(float) - z2["mp"].astype(float)))))
    infos = pickle.load(open(a.pkl, "rb"))["infos"]
    sel = [inf for k, inf in enumerate(infos) if k % a.stride == 0]
    res = {c: [] for c in CANDS}
    hd_err, fut_err, ego_fwd = [], {1: [], 2: [], 3: []}, []
    for inf in sel:
        o = OBJ[gi[inf["token"]]]
        gb = np.asarray(inf["gt_boxes"]).reshape(-1, 7); gn = np.asarray(inf["gt_names"]).reshape(-1).astype(str)
        g7 = np.array([TO_GGS.get(nm, -1) for nm in gn])
        gv = np.asarray(inf["gt_velocity"]).reshape(-1, 2)
        gf = np.asarray(inf["gt_agent_fut_trajs"], float).reshape(len(gb), 12, 2)
        gm = np.asarray(inf["gt_agent_fut_masks"]).reshape(len(gb), 12)
        ef = np.asarray(inf["gt_ego_fut_trajs"], float).cumsum(0)
        ex, ey = CANDS["lidar→GGS 회전 (x=y_l, y=-x_l) [채택]"](ef[-1, 0], ef[-1, 1])
        if np.hypot(ex, ey) > 5:
            ego_fwd.append(ex / np.hypot(ex, ey))
        for k in range(8):
            if o[k, 0] < 0.5:
                continue
            c = int(o[k, 1]); p = o[k, 2:4].astype(float)
            m = np.where(g7 == c)[0]
            for name, f in CANDS.items():
                if len(m) == 0:
                    res[name].append(np.inf); continue
                gx, gy = f(gb[m, 0], gb[m, 1])
                res[name].append(float(np.hypot(gx - p[0], gy - p[1]).min()))
            if len(m) == 0:
                continue
            gx, gy = CANDS["lidar→GGS 회전 (x=y_l, y=-x_l) [채택]"](gb[m, 0], gb[m, 1])
            dd = np.hypot(gx - p[0], gy - p[1]); j = m[int(dd.argmin())]
            if dd.min() > 2.0:
                continue
            vx, vy = CANDS["lidar→GGS 회전 (x=y_l, y=-x_l) [채택]"](gv[j, 0], gv[j, 1])
            if np.hypot(vx, vy) > 2.0 and np.isfinite(o[k, 6]):
                d = np.arctan2(vy, vx) - o[k, 6]
                hd_err.append(float(np.degrees(np.abs((d + np.pi) % (2 * np.pi) - np.pi))))
            if o[k, 7] == 1:
                cum = np.cumsum(gf[j], 0)
                for s in (1, 2, 3):
                    f_ = o[k, 9 + 2 * (s - 1): 11 + 2 * (s - 1)]
                    if np.isfinite(f_).all() and gm[j, :2 * s].all():
                        tx, ty = CANDS["lidar→GGS 회전 (x=y_l, y=-x_l) [채택]"](cum[2 * s - 1, 0], cum[2 * s - 1, 1])
                        fut_err[s].append(float(np.hypot(tx - f_[0], ty - f_[1])))
    rep["obj_align"] = {name: dict(n=len(v), median_m=float(np.median(v)), prec2m=float((np.array(v) < 2).mean()),
                                   prec4m=float((np.array(v) < 4).mean())) for name, v in res.items()}
    rep["heading_vs_gt_velocity_deg"] = dict(n=len(hd_err), median=float(np.median(hd_err)), within45=float((np.array(hd_err) <= 45).mean()))
    rep["fut_err_m"] = {f"{s}s": dict(n=len(v), median=float(np.median(v)), rms=float(np.sqrt(np.mean(np.square(v))))) for s, v in fut_err.items()}
    rep["ego_future_forward_cos"] = dict(n=len(ego_fwd), median=float(np.median(ego_fwd)), frac_pos=float((np.array(ego_fwd) > 0).mean()))
    # 지도: GT 정답 답을 같은 encode 로 → 같은 칸 비교(부호 규약이 같으면 차가 작다)
    want = {inf["token"] for inf in sel}
    dl = {0: [], 1: []}; n_gt = 0
    for line in open(a.gt_ans):
        i = line.find('"token": "'); tok = line[i + 10:i + 42]
        if tok not in want:
            continue
        d = json.loads(line)
        txt = d.get("answer") or d.get("gt_text") or d.get("text")
        _, mg, _ = encode(C.parse_answer(txt))
        mt = MP[gi[tok]]; n_gt += 1
        for s in range(3):
            for q in range(4):
                vt, vg = mt[4 + 4 * s + q], mg[4 + 4 * s + q]
                if np.isfinite(vt) and np.isfinite(vg):
                    dl[q // 2].append(float(vt - vg))
    rep["map_lat_teacher_minus_gt"] = {k: dict(n=len(v), median=float(np.median(v)), mad=float(np.median(np.abs(v))),
                                               within1m=float((np.abs(v) < 1).mean())) for k, v in zip(("div", "bnd"), (dl[0], dl[1]))}
    rep["map_n_gt_answers"] = n_gt
    rep["n_frames"] = len(sel)
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
