# 수정(2026-12-03): 새 파일 — B2D 개선 선택용 표적 학습 경로 조각 T24 (docs/b2d_improve_prereg_20261203.md §2). CPU 전용.
#   조각 규칙은 tools/b2d_control/make_training_cuts_20261130.py 와 같다(학습 경로 하나의 시나리오 하나, 220 과 50 m 안이면 제외).
#   다른 점(결과 전 고정): (1) 트리거 뒤 최소 길이 60 m(종전 80 m), (2) 유형별 개수 ALLOC(§1 손실 비례),
#   (3) 48 조각(train_cuts/manifest.json)에 쓰인 (학습 경로, 시나리오 순번)은 뺀다, (4) 유형 안에서 근사 길이가 짧은 순(같으면 경로 id·순번),
#   서로 다른 학습 경로에서. 무작위 없음.
#   (5) 학습 경로 90 개는 같은 장소를 날씨만 바꿔 되풀이한다 → 트리거가 이미 고른 조각·48 조각 트리거와 30 m 안이면 먼저 건너뛰고,
#       그런 후보로 개수를 못 채우는 유형에 한해 남은 자리를 같은 장소·다른 날씨 후보로 채운다(manifest 에 same_place 표시).
import json, math, os, sys
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0, "/home1/irteam/data-vol1/src/HiP-AD_refactor/tools/b2d_control")
from make_training_cuts_20261130 import pts, densify, seg_dist, TRAIN, EVAL, EXCL_M, PRE_MIN_M  # noqa: E402

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/b2d_improve_20261203/t24"
POST_MIN_M = 60.0
ALLOC = {"AccidentTwoWays": 3, "ConstructionObstacleTwoWays": 3, "ParkedObstacleTwoWays": 2,
         "VehicleOpensDoorTwoWays": 2, "HazardAtSideLaneTwoWays": 2,
         "SignalizedJunctionLeftTurn": 2, "NonSignalizedJunctionLeftTurn": 2, "SignalizedJunctionRightTurn": 1,
         "BlockedIntersection": 1, "ControlLoss": 2, "HighwayExit": 2, "InterurbanActorFlow": 2}
assert sum(ALLOC.values()) == 24


def main():
    used48 = {(c["route"], c["scen_index"]) for c in
              json.load(open(f"{ROOT}/results/b2d_agent_fix_20261130/train_cuts/manifest.json"))["cuts"]}
    ev = ET.parse(EVAL).getroot()
    ref = []
    for r in ev.iter("route"):
        if r.get("town") != "Town12":
            continue
        ref.append(pts(r))
        for s in r.iter("scenario"):
            tp = s.find("trigger_point")
            ref.append(np.array([[float(tp.get("x")), float(tp.get("y"))]]))
    ref = np.concatenate(ref)
    tr = ET.parse(TRAIN).getroot()
    cands = {t: [] for t in ALLOC}
    for r in tr.iter("route"):
        P = pts(r)
        for si, s in enumerate(r.iter("scenario")):
            t = s.get("type")
            if t not in cands or (r.get("id"), si) in used48:
                continue
            tp = s.find("trigger_point")
            T = np.array([float(tp.get("x")), float(tp.get("y"))])
            ds = [seg_dist(T, P[i], P[i + 1]) for i in range(len(P) - 1)]
            k = int(np.argmin([d for d, _ in ds]))
            st = k
            while st > 0 and np.linalg.norm(T - P[st]) < PRE_MIN_M:
                st -= 1
            en = k + 1; acc = np.linalg.norm(P[en] - T)
            while acc < POST_MIN_M and en + 1 < len(P):
                acc += np.linalg.norm(P[en + 1] - P[en]); en += 1
            poly = np.concatenate([P[st:k + 1], T[None], P[k + 1:en + 1]])
            dmin = float(np.min(np.linalg.norm(densify(poly)[:, None, :] - ref[None, :, :], axis=-1)))
            L = float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1)))
            cands[t].append(dict(route=r.get("id"), scen_index=si, name=s.get("name"), type=t, start_kp=st, end_kp=en,
                                 trigger=T.tolist(), approx_len_m=round(L, 1), min_dist_to_220_m=round(dmin, 1),
                                 excluded=dmin < EXCL_M, _r=r, _s=s, _st=st, _en=en))
    new = ET.Element("routes")
    man = dict(rule=dict(excl_m=EXCL_M, pre_min_m=PRE_MIN_M, post_min_m=POST_MIN_M, alloc=ALLOC,
                         order="approx_len asc, route id, scen_index; distinct training routes; not in 48-cut set"),
               counts={}, cuts=[])
    cid = 0
    placed = [c["trigger"] for c in json.load(open(f"{ROOT}/results/b2d_agent_fix_20261130/train_cuts/manifest.json"))["cuts"]]
    for t, nt in ALLOC.items():
        ok = sorted([c for c in cands[t] if not c["excluded"]], key=lambda c: (c["approx_len_m"], int(c["route"]), c["scen_index"]))
        pick, used = [], set()
        for c in ok:
            if c["route"] in used:
                continue
            if any(np.linalg.norm(np.array(c["trigger"]) - np.array(q)) < 30.0 for q in placed):
                continue
            pick.append(c); used.add(c["route"]); placed.append(c["trigger"])
            if len(pick) >= nt:
                break
        for c in ok:   # 같은 장소·다른 날씨로 채움(부족할 때만)
            if len(pick) >= nt:
                break
            if c["route"] in used or c in pick:
                continue
            c["same_place"] = True
            pick.append(c); used.add(c["route"])
        assert len(pick) == nt, (t, len(pick))
        man["counts"][t] = dict(total=len(cands[t]), not_excluded=len(ok), picked=len(pick))
        for c in pick:
            r, s = c["_r"], c["_s"]
            nr = ET.SubElement(new, "route", dict(id=f"8{cid:03d}", town="Town12"))
            nr.append(r.find("weathers"))
            wps = ET.SubElement(nr, "waypoints")
            for p in list(r.find("waypoints"))[c["_st"]:c["_en"] + 1]:
                ET.SubElement(wps, "position", dict(p.attrib))
            sc = ET.SubElement(nr, "scenarios"); sc.append(s)
            man["cuts"].append({k: v for k, v in c.items() if not k.startswith("_")} | dict(cut_id=f"8{cid:03d}"))
            cid += 1
    os.makedirs(OUT, exist_ok=True)
    ET.indent(new)
    open(f"{OUT}/cuts_t24.xml", "w").write(ET.tostring(new, encoding="unicode"))
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
    for c in man["cuts"]:
        print(c["cut_id"], c["type"], c["route"], c["scen_index"], c["approx_len_m"], c["min_dist_to_220_m"], c.get("same_place", ""))
    print("총 근사 길이", round(sum(c["approx_len_m"] for c in man["cuts"]), 1))


if __name__ == "__main__":
    main()
