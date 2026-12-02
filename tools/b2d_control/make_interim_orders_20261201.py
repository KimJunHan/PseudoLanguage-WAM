# 수정(2026-12-01): 새 파일 — 중간 판정용 경로 순서(사전 등록 docs/b2d_agent_fix_20261130.md §7.3). CPU. 결과를 읽지 않고 경로 정의만으로 정한다.
#   (1) 선택 실행: 같은 48 조각, 같은 파일 이름 cuts_all.xml(→ 실행기 SET_TAG custom_cuts_all, 판정 도구 경로 그대로)을 다른 폴더에 순서만 바꿔 쓴다.
#       우선 집합 P(18) = ControlLoss 3 조각((a) 의 기제 대상) + 나머지 15 유형의 첫 조각(cut id 가 가장 작은 것). 나머지 30 은 id 순.
#       실행기는 8 조각으로 연속 분할(조각 k = 6k..6k+5)하고 조각마다 앞에서부터 돈다 → P 를 위치 0·1·2 에 위치 우선으로 놓는다.
#   (2) 220 실행: 같은 220 경로, 시나리오 유형(44 종 × 5) 을 돌림 순서로 섞은 순서. 실행기 16 조각·동시 8 은 조각 0..7 을 먼저 돈다 →
#       S[0:48](44 유형 전부 + 4) 를 조각 0..7 의 위치 0..5 에 놓는다. 중간 판정 집합 = S[0:48].
#   경로 내용(웨이포인트·시나리오·날씨)은 바이트 그대로 옮긴다. 경로 집합이 원본과 같은지 확인한다.
import copy, json, os, sys
import xml.etree.ElementTree as ET

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
C = f"{R}/results/b2d_agent_fix_20261130"
SEL_SRC = f"{C}/train_cuts/cuts_all.xml"
SEL_OUT = f"{C}/train_cuts_prio/cuts_all.xml"
B_SRC = f"{R}/bench2drive/leaderboard/data/bench2drive220.xml"
B_OUT = f"{C}/b2d220_interleaved/bench2drive220_interleaved_20261201.xml"
META = f"{C}/interim_orders_20261201.json"


def bounds(n, k):
    return [n * i // k for i in range(k + 1)]


def deal(order, nsplit, first_wave):
    """order(경로 목록)를 실행기 연속 분할 경계에 맞춰, 앞 first_wave 조각에 위치 우선으로 먼저 채우고 나머지 조각을 같은 방식으로 채운다."""
    b = bounds(len(order), nsplit); L = [b[i + 1] - b[i] for i in range(nsplit)]
    slots = [[None] * L[i] for i in range(nsplit)]
    it = iter(order)
    for group in (range(first_wave), range(first_wave, nsplit)):
        for j in range(max(L)):
            for k in group:
                if j < L[k]:
                    slots[k][j] = next(it)
    out = [x for s in slots for x in s]
    assert None not in out and len(out) == len(order)
    return out, L


def write(root, routes, path):
    new = ET.Element(root.tag, root.attrib)
    for r in routes:
        new.append(copy.deepcopy(r))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = ET.tostring(new, encoding="unicode")
    if os.path.exists(path) and open(path).read() != data:
        sys.exit(f"{path} 가 이미 있고 내용이 다르다 — 사전 등록된 순서를 바꾸지 않는다")
    open(path, "w").write(data)


def rid(r): return r.get("id")
def stype(r):
    s = [sc.get("type") for sc in r.iter("scenario")]
    return s[0] if s else "none"


# (1) 선택
root = ET.parse(SEL_SRC).getroot(); rs = list(root.iter("route")); by = {rid(r): r for r in rs}
types = {}
for r in rs:
    types.setdefault(stype(r), []).append(rid(r))
P = sorted(types["ControlLoss"], key=int) + sorted([sorted(v, key=int)[0] for t, v in types.items() if t != "ControlLoss"], key=int)
rest = sorted([k for k in by if k not in P], key=int)
sel_order, sel_L = deal([by[k] for k in P + rest], 8, 8)
assert sorted(map(rid, sel_order)) == sorted(by)
write(root, sel_order, SEL_OUT)
# (2) 220
root2 = ET.parse(B_SRC).getroot(); rs2 = list(root2.iter("route")); by2 = {rid(r): r for r in rs2}
t2 = {}
for r in rs2:
    t2.setdefault(stype(r), []).append(rid(r))
for t in t2:
    t2[t].sort(key=int)
S = [t2[t][i] for i in range(max(map(len, t2.values()))) for t in sorted(t2) if i < len(t2[t])]
b_order, b_L = deal([by2[k] for k in S], 16, 8)
assert sorted(map(rid, b_order)) == sorted(by2)
write(root2, b_order, B_OUT)
pos = {rid(r): i for i, r in enumerate(b_order)}
bb = bounds(220, 16)
first_wave_first6 = [rid(b_order[bb[k] + j]) for k in range(8) for j in range(6)]
assert sorted(first_wave_first6, key=int) == sorted(S[:48], key=int)
meta = dict(
    selection=dict(xml=SEL_OUT, priority_route_ids=[f"RouteScenario_{k}_rep0" for k in P], K=len(P),
                   split_lengths=sel_L, order=[rid(r) for r in sel_order]),
    b2d220=dict(xml=B_OUT, interim_route_ids=[f"RouteScenario_{k}_rep0" for k in S[:48]], K_per_fold=48,
                interim_types=sorted({stype(by2[k]) for k in S[:48]}), split_lengths=b_L, order=[rid(r) for r in b_order]),
)
json.dump(meta, open(META, "w"), indent=1)
print(f"선택 우선 집합 {len(P)}: {P}\n  → {SEL_OUT} (조각 길이 {sel_L})")
print(f"220 중간 집합 48(유형 {len(meta['b2d220']['interim_types'])} 종) → {B_OUT} (조각 길이 {b_L})\n메타 {META}")
