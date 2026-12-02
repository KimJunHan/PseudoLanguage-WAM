# 수정(2026-11-25): 사용자 지시 "VLM 교사 답의 지도 오프셋이 학생 1단계 지도 예측보다 정확한 부분집단이 있는가" — 새 파일.
"""교사 답의 지도 수치(teacher_geom.npz map 16 칸: [횡단보도 거리, 차선 수, 경계 수, (0/10/20 m 단면) × (차선 왼·오, 경계 왼·오), 자유거리])
중 단면 횡거리 12 칸과 횡단보도 거리를, 같은 정의(tools/vla_teacher/common_v2.lane_offsets — 교사 정답을 만든 함수 그대로)로
GT(info map_annos) 와 학생 지도 예측(점수 ≥ 0.3 인 선)에서 계산한 값과 비교한다(CPU).
비교는 GT·교사·학생 세 값이 모두 있는 칸에서만. 오차 = |값 − GT| (m). 장면 단위 붓스트랩 1,000 회 95 % 구간.
부분집단 = 칸 종류(차선/경계 × 왼/오) × 단면(0/10/20 m).
사용: python tools/lang_distill_study/teacher_vs_student_map.py --pred <results.pkl> --infos <info pkl> --out <json>
"""
import argparse
import io
import json
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, "tools/vla_teacher")
import common_v2 as C  # noqa: E402
from common import PED_CROSS_RANGE  # noqa: E402  (교사 정답의 횡단보도 거리 상한 — 같은 상수)

KEYS = [(y, k) for y in ("0", "10", "20") for k in ("div_l", "div_r", "bnd_l", "bnd_r")]
MAP_IDX = {"divider": 1, "boundary": 2, "ped_crossing": 0}   # 학생 지도 라벨: 0 횡단보도, 1 차선, 2 경계(평가 config map_classes 순서)


class _CPU(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "torch.storage" and n == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(m, n)


def ped_dist(polys):
    from shapely.geometry import LineString, Point, Polygon
    o = Point(0.0, 0.0); best = None
    for pl in polys:
        pl = np.asarray(pl, np.float64)
        if len(pl) < 2:
            continue
        g = Polygon(pl) if (len(pl) >= 4 and np.allclose(pl[0], pl[-1])) else LineString(pl)
        if not g.is_valid:
            g = LineString(pl)
        d = g.distance(o)
        best = d if best is None else min(best, d)
    return best


def raw_offsets(ma):
    """common_v2.lane_offsets 와 같은 계산(반올림 없이 — 학생·GT 는 연속값)."""
    out = {}
    for y in ("0", "10", "20"):
        for key, cls in (("div", 1), ("bnd", 2)):
            xs = C._cross_x(ma.get(cls, []), float(y))
            L = [-x for x in xs if x < 0]; R = [x for x in xs if x >= 0]
            out[(y, key + "_l")] = min(L) if L else None
            out[(y, key + "_r")] = min(R) if R else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--infos", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--geom", default="data/nuscenes/laq_cache/geom/teacher_geom.npz")
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    res = _CPU(open(a.pred, "rb")).load()
    assert len(res) == len(infos)
    G = np.load(a.geom); tix = {t: i for i, t in enumerate(G["tokens"])}
    rows = []
    for info, r in zip(infos, res):
        gi = tix[info["token"]]
        tm, tv = G["map"][gi], G["map_valid"][gi]
        ma = info["map_annos"]
        p = r["img_bbox"]
        sc = np.asarray(p["scores"]); lb = np.asarray(p["labels"])
        sma = {c: [np.asarray(p["vectors"][i]) for i in np.where((sc >= a.thr) & (lb == c))[0]] for c in (0, 1, 2)}
        g_off, s_off = raw_offsets(ma), raw_offsets(sma)
        for k, key in enumerate(KEYS):
            ti = 3 + k
            if tv[ti] and g_off[key] is not None and s_off[key] is not None:
                rows.append(dict(scene=info["scene_token"], grp=f"{key[1]}@{key[0]}m",
                                 et=abs(float(tm[ti]) - g_off[key]), es=abs(s_off[key] - g_off[key])))
        gp = ped_dist(ma.get(0, [])); sp = ped_dist(sma[0])
        if tv[0] and gp is not None and sp is not None and gp <= PED_CROSS_RANGE:
            rows.append(dict(scene=info["scene_token"], grp="ped_crossing_dist", et=abs(float(tm[0]) - gp), es=abs(sp - gp)))
    scenes = sorted({r["scene"] for r in rows}); sid = {s: i for i, s in enumerate(scenes)}
    rng = np.random.default_rng(0); boots = [rng.integers(0, len(scenes), len(scenes)) for _ in range(1000)]

    def summ(sel):
        dt = np.array([r["et"] - r["es"] for r in sel]); sc_ = np.array([sid[r["scene"]] for r in sel])
        S = np.bincount(sc_, weights=dt, minlength=len(scenes)); N = np.bincount(sc_, minlength=len(scenes))
        bm = [S[b].sum() / max(N[b].sum(), 1) for b in boots]
        return dict(n=len(sel), teacher=float(np.mean([r["et"] for r in sel])), student=float(np.mean([r["es"] for r in sel])),
                    diff=float(dt.mean()), ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                    teacher_better_frac=float((dt < 0).mean()))
    groups = {"all_offsets": [r for r in rows if r["grp"] != "ped_crossing_dist"]}
    for g in sorted({r["grp"] for r in rows}):
        groups[g] = [r for r in rows if r["grp"] == g]
    out = {k: summ(v) for k, v in groups.items() if len(v) >= 30}
    better = [dict(group=k, **v) for k, v in out.items() if v["ci95"][1] < 0]
    json.dump(dict(pred=a.pred, infos=a.infos, thr=a.thr, groups=out, teacher_better_significant=better), open(a.out, "w"), indent=1)
    for k, v in out.items():
        print(k, v["n"], round(v["teacher"], 3), round(v["student"], 3), [round(x, 3) for x in v["ci95"]])
    print("교사가 유의하게 나은 부분집단:", better)


if __name__ == "__main__":
    main()
