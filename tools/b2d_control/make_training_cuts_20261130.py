# 수정(2026-11-30): 새 파일 — 에이전트 수정 선택용 학습 경로 조각(docs/b2d_agent_fix_20261130.md §3). CPU 전용, CARLA 불필요.
#   입력: bench2drive/leaderboard/data/routes_training.xml(Town12 90 경로, 키 웨이포인트 ≈ 100–250 m 간격 + 시나리오 4,629 개),
#         bench2drive/leaderboard/data/bench2drive220.xml(220 평가 경로, 2 m 간격 웨이포인트 + 트리거).
#   조각 = 학습 경로 하나의 시나리오 하나: 트리거가 놓인 키 구간(트리거에서 키 꺾은선까지 거리 최소인 구간 k→k+1)의 시작 키점 k
#     (트리거까지 30 m 미만이면 k−1)부터, 트리거 뒤 누적 80 m 이상이 되는 첫 키점까지. 시나리오는 그 하나만 넣는다(날씨는 원 경로 것).
#     키점 사이 실제 길은 평가기의 GlobalRoutePlanner 가 정한다(리더보드 원 경로 해석과 같은 방식).
#   제외: 조각의 꺾은선(키점 사이 2 m 간격 직선 보간 — 근사)이나 트리거가 220 평가 경로(같은 마을 Town12)의 웨이포인트·트리거와 50 m 안이면 뺀다.
#     직선 보간은 굽은 길에서 실제 길과 어긋날 수 있어 근사다(한계로 기록). 같은 학습 경로 안 다른 시나리오는 넣지 않는다.
#   유형: 220 실패 유형(진단 C1–C6). 유형마다 최대 PER_TYPE 개를 서로 다른 학습 경로에서 고정 규칙(경로 id·시나리오 순서)으로 고른다(무작위 없음).
#   출력: results/b2d_agent_fix_20261130/train_cuts/{cuts_all.xml, manifest.json}
import json, math, os, sys
import xml.etree.ElementTree as ET
import numpy as np

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
TRAIN = f"{ROOT}/bench2drive/leaderboard/data/routes_training.xml"
EVAL = f"{ROOT}/bench2drive/leaderboard/data/bench2drive220.xml"
OUT = f"{ROOT}/results/b2d_agent_fix_20261130/train_cuts"
EXCL_M = 50.0
PRE_MIN_M, POST_MIN_M = 30.0, 80.0
PER_TYPE = int(os.environ.get("PER_TYPE", 3))
TYPES = ["AccidentTwoWays", "ConstructionObstacleTwoWays", "ParkedObstacleTwoWays", "HazardAtSideLaneTwoWays",
         "VehicleOpensDoorTwoWays", "ParkingExit", "ControlLoss", "HighwayExit", "InterurbanActorFlow",
         "MergerIntoSlowTrafficV2", "SignalizedJunctionLeftTurn", "NonSignalizedJunctionLeftTurn",
         "BlockedIntersection", "StaticCutIn", "Accident", "VehicleTurningRoute", "HardBreakRoute"]


def pts(route):
    return np.array([[float(p.get("x")), float(p.get("y"))] for p in route.find("waypoints")])


def densify(P, step=2.0):
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.concatenate(out)


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t * ab)), t


def main():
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
    cands = {t: [] for t in TYPES}
    for r in tr.iter("route"):
        P = pts(r)
        for si, s in enumerate(r.iter("scenario")):
            t = s.get("type")
            if t not in cands:
                continue
            tp = s.find("trigger_point")
            T = np.array([float(tp.get("x")), float(tp.get("y"))])
            ds = [seg_dist(T, P[i], P[i + 1]) for i in range(len(P) - 1)]
            k = int(np.argmin([d for d, _ in ds]))
            off_route = ds[k][0]
            st = k
            while st > 0 and np.linalg.norm(T - P[st]) < PRE_MIN_M:
                st -= 1
            en = k + 1; acc = np.linalg.norm(P[en] - T)
            while acc < POST_MIN_M and en + 1 < len(P):
                acc += np.linalg.norm(P[en + 1] - P[en]); en += 1
            poly = np.concatenate([P[st:k + 1], T[None], P[k + 1:en + 1]])
            dense = densify(poly)
            dmin = float(np.min(np.linalg.norm(dense[:, None, :] - ref[None, :, :], axis=-1)))
            cands[t].append(dict(route=r.get("id"), scen_index=si, name=s.get("name"), type=t, start_kp=st, end_kp=en,
                                 trigger=T.tolist(), trigger_off_keypolyline_m=round(off_route, 1),
                                 approx_len_m=round(float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1))), 1),
                                 min_dist_to_220_m=round(dmin, 1), excluded=dmin < EXCL_M, _r=r, _s=s, _st=st, _en=en))
    new = ET.Element("routes")
    man = dict(rule=dict(excl_m=EXCL_M, pre_min_m=PRE_MIN_M, post_min_m=POST_MIN_M, per_type=PER_TYPE,
                         note="키점 사이 직선 보간 근사로 50 m 판정; 유형별 경로 id·시나리오 순서로 고정 선택(경로당 같은 유형 1 개)"),
               counts={}, cuts=[])
    cid = 0
    for t in TYPES:
        ok = [c for c in cands[t] if not c["excluded"]]
        ok.sort(key=lambda c: (int(c["route"]), c["scen_index"]))
        pick, used = [], set()
        for c in ok:   # 서로 다른 학습 경로에서
            if c["route"] in used:
                continue
            pick.append(c); used.add(c["route"])
            if len(pick) >= PER_TYPE:
                break
        man["counts"][t] = dict(total=len(cands[t]), not_excluded=len(ok), picked=len(pick))
        for c in pick:
            r, s = c["_r"], c["_s"]
            nr = ET.SubElement(new, "route", dict(id=f"9{cid:03d}", town="Town12"))
            nr.append(r.find("weathers"))
            wps = ET.SubElement(nr, "waypoints")
            for p in list(r.find("waypoints"))[c["_st"]:c["_en"] + 1]:
                ET.SubElement(wps, "position", dict(p.attrib))
            sc = ET.SubElement(nr, "scenarios"); sc.append(s)
            man["cuts"].append({k: v for k, v in c.items() if not k.startswith("_")} | dict(cut_id=f"9{cid:03d}"))
            cid += 1
    os.makedirs(OUT, exist_ok=True)
    ET.indent(new)
    open(f"{OUT}/cuts_all.xml", "w").write(ET.tostring(new, encoding="unicode"))
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
    for t, v in man["counts"].items():
        print(f"{t:32s} 전체 {v['total']:4d}  50m 밖 {v['not_excluded']:4d}  선택 {v['picked']}")
    print(f"조각 {cid} 개 → {OUT}/cuts_all.xml")


if __name__ == "__main__":
    main()
