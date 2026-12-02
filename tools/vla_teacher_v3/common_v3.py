# 수정(2026-12-01): 교사 재생성 v3 (사용자 결정 12-01 20시대: 물체 칸 늘리기 · 먼 거리 전용 질문 · 고해상도 잘라내기).
#   설계 문서 docs/teacher_regen_v3_20261201.md. v2(tools/vla_teacher/common_v2.py, data/vla_teacher/v2/)는 수정하지 않고
#   import 해서 재사용만 한다. 산출물은 새 폴더 data/vla_teacher/v3/ (기존 파일 덮어쓰기 없음).
"""v3 정답·프롬프트 공용 모듈 (nuScenes).

질문 두 종류(같은 교사 하나가 둘 다 학습 — 행 종류 qtype):
  Q1 'main'  : v2 정답 4 줄 사이에 'More:' 줄을 끼운 5 줄.
               'Objects:' 줄 = v2 와 비트 단위 같은 8 칸(같은 중요도 규칙·같은 순서) — v2 파서·v2 캐시 폴더 위치 의미 유지.
               'More:'    줄 = 중요도 순위 9..K 의 물체(K-8 칸, v2 와 같은 57 토큰 칸 문법, 거리순), 빈 칸 <none><_>×56.
               Map / Intent / Action 줄 = v2 레코드의 줄을 그대로 복사(라벨 의미 불변 — 비교 귀속을 칸 수로 한정).
  Q2 'far'   : 먼 거리 전용 질문. 입력 = 카메라별 '먼 거리 띠'(지평선 근처 가로 띠, 보정값만으로 정한 고정 기하 규칙 —
               crop_v3.py) 를 원본 해상도에서 잘라 같은 화소 예산(200·28·28)으로 넣는다 → 띠 안 물체가 v2 전체 영상 대비 ≈ 2 배 크기.
               정답 = 'Far: ' + M 칸, 칸 = CLS SEC SN SN UN UN HEAD MOTION (26 토큰; 미래·TTC 없음), 빈 칸 <none><_>×25.
               대상 = 후보 GT(v2 와 같은 필터: LiDAR 점 ≥ 1 · 10 클래스 · 55 m) 중 FAR_MIN < 거리 ≤ 55 m,
               v2 중요도 키(경로 회랑 → 접근 TTC → VRU → 근접)로 M 개를 고른 뒤 거리순.
특수 토큰은 v2 와 완전히 같다(새 토큰 없음) → 토크나이저·임베딩 행 배치가 v2 교사와 같다.
정답 길이는 질문마다 표본 무관 고정(Q1 = 547 + 'More' 줄, Q2 = 'Far' 줄) — test_v3_cpu.py 가 실제 토크나이저로 검사.
"""
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_V2 = os.path.join(os.path.dirname(_HERE), "vla_teacher")
if _V2 not in sys.path:
    sys.path.insert(0, _V2)
import common_v2 as V  # noqa: E402  (재사용만 — 수정 금지)
from common import DET_CLASSES, OBJ_RANGE, MOVING_TH, sector, bearing_xy  # noqa: E402

ANSWER_FORMAT = "v3-main+far"
SPECIAL_TOKENS = list(V.SPECIAL_TOKENS)       # v2 와 같은 목록·순서

# ---------------------------------------------------------------- 상수(설계 문서 §2, 근거는 explore_v3.py 결과)
N_V2_SLOTS = V.MAX_OBJECTS                     # 8 — 'Objects:' 줄(v2 그대로)
K_TOTAL_DEFAULT = 16                           # Q1 전체 칸 수(8 + 'More' 8). 후보 12/16/24 — §2.1
SLOT = V.SLOT_FIELDS_NUMERIC                   # 57
FAR_MIN = 20.0                                 # m, 먼 거리 질문 하한(현 교사 재현율 20–30 m .05, 30–55 m .01)
FAR_MAX = OBJ_RANGE                            # 55 m (v2 와 같은 상한)
M_FAR_DEFAULT = 16                             # Q2 칸 수 — §2.2
FAR_SLOT = 26                                  # CLS1 SEC1 x5 y5 l4 w4 HEAD1 MOTION5
FAR_FIELDS = (("det", 0, 21), ("track", 21, 26))
HDR_MORE = "\nMore: "
HDR_FAR = "Far: "


# ---------------------------------------------------------------- 물체 순위(v2 select_objects 와 같은 키, 절단 전 전체)
def ranked_candidates(info, v0):
    """v2 select_objects 와 같은 필터·같은 중요도 키로 '모든' 후보를 순위대로 반환(절단 없음).
    rows[i] 는 v2 의 row 형식(box_index 포함) + '_k'(정렬 키)·'_d'(거리). rows[:8] 를 거리순 정렬하면 v2 선택과 같다."""
    boxes = np.asarray(info["gt_boxes"], np.float64)
    names = np.asarray(info["gt_names"]); vel = np.asarray(info["gt_velocity"], np.float64)
    npts = np.asarray(info["num_lidar_pts"]); inst = list(info.get("instance_inds", [-1] * len(boxes)))
    path, path_src = V.corridor_path(info, v0)
    vego = np.array([0.0, v0])
    rows = []
    for j in range(len(boxes)):
        name = str(names[j])
        if not npts[j] > 0 or name not in DET_CLASSES:
            continue
        x, y = float(boxes[j, 0]), float(boxes[j, 1])
        dist = (x * x + y * y) ** 0.5
        if dist > OBJ_RANGE:
            continue
        vx, vy = float(vel[j, 0]), float(vel[j, 1])
        fin = bool(np.isfinite(vx) and np.isfinite(vy))
        if not fin:
            vx = vy = 0.0
        spd = (vx * vx + vy * vy) ** 0.5
        moving = spd >= MOVING_TH
        p = np.array([x, y])
        cd = V._seg_dist(p, path)
        rr = float((p @ (np.array([vx, vy]) - vego)) / max(dist, 1e-6))
        ttc = dist / -rr if (moving and rr <= -V.CLOSING_MIN) else None
        if cd <= V.CORRIDOR_HALF:
            tier, key = 1, dist
        elif ttc is not None and ttc <= V.TTC_MAX:
            tier, key = 2, ttc
        elif name in V.VRU and dist <= V.VRU_RANGE:
            tier, key = 3, dist
        else:
            tier, key = 4, dist
        rows.append(dict(
            name=name, sector=sector(bearing_xy(x, y)), lat=V._r1(x), lon=V._r1(y), dist=round(dist, 1),
            vel_sector=sector(bearing_xy(vx, vy)) if moving else None, speed=V._r1(spd) if moving else None,
            reason=V.TIER_NAMES[tier], corridor_dist=round(cd, 2), ttc=None if ttc is None else round(ttc, 2),
            x=round(x, 3), y=round(y, 3), box=[round(float(v), 4) for v in boxes[j, :7]],
            vel_finite=fin, num_lidar_pts=int(npts[j]), instance_ind=int(inst[j]), box_index=j,
            _k=(tier, key, dist), _d=dist))
    rows.sort(key=lambda r: r["_k"])
    return rows, path_src


def _clean(rows):
    out = []
    for r in rows:
        r = dict(r); r.pop("_k", None); r.pop("_d", None); out.append(r)
    return out


def select_main(info, v0, k_total=K_TOTAL_DEFAULT):
    """Q1 물체: (v2 8 칸 rows, More rows, 후보 수). 각각 거리순. v2 8 칸은 common_v2.select_objects 와 같다."""
    if k_total < N_V2_SLOTS:
        raise ValueError(k_total)
    rows, _ = ranked_candidates(info, v0)
    a = sorted(rows[:N_V2_SLOTS], key=lambda r: r["_d"])
    b = sorted(rows[N_V2_SLOTS:k_total], key=lambda r: r["_d"])
    return _clean(a), _clean(b), len(rows)


def select_far(info, v0, m=M_FAR_DEFAULT, far_min=FAR_MIN):
    """Q2 물체: FAR_MIN < 거리 ≤ 55 m 후보를 같은 중요도 키로 M 개 → 거리순. 반환 (rows, 먼 후보 수)."""
    rows, _ = ranked_candidates(info, v0)
    far = [r for r in rows if r["_d"] > far_min]
    return _clean(sorted(far[:m], key=lambda r: r["_d"])), len(far)


def enrich_far(info, objs):
    """먼 칸 필드(위치·크기·진행방위·운동)만 — 미래·TTC 는 Q2 문법에 없다. v2 enrich_objects 와 같은 규칙·같은 범위 검사."""
    boxes = np.asarray(info["gt_boxes"], np.float64)
    vel = np.asarray(info["gt_velocity"], np.float64)
    for r in objs:
        j = r["box_index"]; b = boxes[j]
        r["lat"] = V._r1c(b[0], -99.9, 99.9, "lat"); r["lon"] = V._r1c(b[1], -99.9, 99.9, "lon")
        r["length"] = V._r1c(b[3], 0.0, 99.9, "length"); r["width"] = V._r1c(b[4], 0.0, 99.9, "width")
        r["heading"] = None if r["name"] == "traffic_cone" else sector(bearing_xy(np.cos(b[6]), np.sin(b[6])))
        if r["vel_finite"]:
            spd = float(np.hypot(vel[j, 0], vel[j, 1]))
            r["motion"] = "moving" if spd >= MOVING_TH else "static"
            r["speed"] = V._r1c(spd, 0.0, 99.9, "speed")
        else:
            r["motion"], r["speed"], r["vel_sector"] = "na", None, None
    return objs


# ---------------------------------------------------------------- 조립
def fmt_far_object(r):
    s = V.CLS_TOK[r["name"]] + V.SEC_TOK[r["sector"]] + V._sn(r["lat"]) + V._sn(r["lon"]) + V._un(r["length"]) + V._un(r["width"])
    s += "<na>" if r["heading"] is None else V.HEAD_TOK[r["heading"]]
    if r["motion"] == "na":
        s += V._fill("<na>", 5)
    else:
        s += ("<static>" if r["motion"] == "static" else V.SEC_TOK[r["vel_sector"]]) + V._un(r["speed"])
    return s


def more_line(objs, k_total):
    n = k_total - N_V2_SLOTS
    if len(objs) > n:
        raise ValueError(f"More 물체 {len(objs)} > {n}")
    return "More: " + "".join(V.fmt_object(r) for r in objs) + V._fill("<none>", SLOT) * (n - len(objs))


def build_main_answer(v2_answer, more_objs, k_total=K_TOTAL_DEFAULT):
    """v2 정답(4 줄) 의 Objects 줄 뒤에 More 줄을 끼운다(나머지 줄은 문자 단위 그대로)."""
    lines = v2_answer.split("\n")
    if len(lines) != 4 or not lines[0].startswith("Objects: "):
        raise ValueError("v2 정답 형식 아님")
    return "\n".join([lines[0], more_line(more_objs, k_total)] + lines[1:])


def build_far_answer(objs, m=M_FAR_DEFAULT):
    if len(objs) > m:
        raise ValueError(f"Far 물체 {len(objs)} > {m}")
    return HDR_FAR + "".join(fmt_far_object(r) for r in objs) + V._fill("<none>", FAR_SLOT) * (m - len(objs))


def split_main(answer):
    """Q1 정답 → (v2 정답 문자열, More 줄). v2 파서로 앞뒤를 검사할 수 있게."""
    lines = answer.split("\n")
    if len(lines) != 5 or not lines[1].startswith("More: "):
        raise ValueError("Q1 정답은 5 줄이고 2 번째 줄이 'More: ' 이어야 한다")
    return "\n".join([lines[0]] + lines[2:]), lines[1]


# ---------------------------------------------------------------- 엄격 파서(왕복 일치)
def _parse_slots(body, n, slot_len, parse_obj, base):
    c = V._Cur(body, base=base)
    sp = dict(speed=[], na=[])
    objs, empty = [], 0
    for _ in range(n):
        if c.is_fill("<none>"):
            c.fill("<none>", slot_len, "빈 칸"); empty += 1
        else:
            if empty:
                raise ValueError("빈 칸 뒤에 채운 칸")
            objs.append(parse_obj(c, sp))
    if not c.done():
        raise ValueError("줄 끝에 남은 문자")
    return objs, sp


def _parse_far_obj(c, sp):
    o = dict(name=V.TOK_CLS[c.tok(V.CLS_TOK.values(), "클래스")], sector=V.TOK_SEC[c.tok(V.SEC_TOK.values(), "방위")])
    o["lat"] = float(c.rx(V._SN_RE, "횡")[0]); o["lon"] = float(c.rx(V._SN_RE, "종")[0])
    o["length"] = float(c.rx(V._UN_RE, "길이")[0]); o["width"] = float(c.rx(V._UN_RE, "폭")[0])
    if c.is_fill("<na>"):
        sp["na"].append(c.fill("<na>", 1, "진행방위")); o["heading"] = None
    else:
        o["heading"] = V.TOK_HEAD[c.tok(V.HEAD_TOK.values(), "진행방위")]
    if c.is_fill("<na>"):
        sp["na"].append(c.fill("<na>", 5, "운동")); o.update(motion="na", vel_sector=None, speed=None)
    else:
        t = c.tok(["<static>"] + list(V.SEC_TOK.values()), "운동")
        o["motion"] = "static" if t == "<static>" else "moving"
        o["vel_sector"] = None if t == "<static>" else V.TOK_SEC[t]
        v, span = c.rx(V._UN_RE, "속력"); o["speed"] = float(v); sp["speed"].append(span)
    return o


def parse_far(text, m=M_FAR_DEFAULT):
    """반환 (objs, spans dict(speed, na))."""
    if not text.startswith(HDR_FAR) or "\n" in text:
        raise ValueError("Far 머리말/한 줄 아님")
    return _parse_slots(text[len(HDR_FAR):], m, FAR_SLOT, _parse_far_obj, len(HDR_FAR))


def parse_main(text, k_total=K_TOTAL_DEFAULT):
    """반환 (dict(v2=v2 parse 결과, more=[물체]), spans(answer 기준 문자 구간: lines, speed, na))."""
    v2_text, more = split_main(text)
    p2, sp2 = V._parse_full(v2_text)
    lines = text.split("\n")
    off = len(lines[0]) + 1                                          # More 줄 시작
    shift = len(more) + 1                                            # v2 문자 구간 중 Map 이후를 미는 양
    objs, spm = _parse_slots(more[len("More: "):], k_total - N_V2_SLOTS, SLOT,
                             lambda c, sp: V._parse_object(c, "numeric", sp), off + len("More: "))

    def mv(s):
        return [s[0] + shift, s[1] + shift] if s[0] >= sp2["lines"]["objects"][1] else list(s)
    L = {k: mv(v) for k, v in sp2["lines"].items()}
    L["more"] = [off, off + len(more)]
    spans = dict(lines=L, speed=sorted([mv(s) for s in sp2["speed"]] + spm["speed"]),
                 na=sorted([mv(s) for s in sp2["na"]] + spm["na"]))
    return dict(v2=p2, more=objs), spans


def format_far(objs, m=M_FAR_DEFAULT):
    return build_far_answer(objs, m)


def loss_mask_main(spans, future_complete_, prev_available_):
    lm = list(spans["na"])
    if not future_complete_:
        lm += [spans["lines"]["intent"], spans["lines"]["action"]]
    if not prev_available_:
        lm += spans["speed"]
    return V.merge_spans(lm)


def loss_mask_far(spans, prev_available_):
    lm = list(spans["na"])
    if not prev_available_:
        lm += spans["speed"]
    return V.merge_spans(lm)


# ---------------------------------------------------------------- 지시문
def main_instruction(k_total=K_TOTAL_DEFAULT):
    """v2 지시문(build_instruction 기본 모드) 에서 'Answer in exactly four lines' 문장과 Objects 설명 뒤에 More 줄 설명을 넣는다."""
    base = V.build_instruction("current", "numeric")
    a = "Answer in exactly four lines"
    if base.count(a) != 1:
        raise RuntimeError("v2 지시문 형식이 바뀌었다")
    s = base.replace(a, "Answer in exactly five lines")
    anchor = "\nMap: <pc>"
    if s.count(anchor) != 1:
        raise RuntimeError("v2 지시문 Map 앵커 없음")
    n = k_total - N_V2_SLOTS
    more = (f"\nMore: exactly {n} further slots in the same slot format for the next most relevant objects after the "
            f"8 above (same priority order), nearest first; then empty slots <none> followed by {SLOT - 1} <_>.")
    return s.replace(anchor, more + anchor)


FAR_SYSTEM = (
    "You are a driving teacher model for an autonomous vehicle. You see high-resolution horizontal crops around the "
    "horizon of each surround-view camera, for the previous frame (0.5 s earlier) and the current frame. You must list "
    "the distant objects.")


def far_instruction(m=M_FAR_DEFAULT, far_min=FAR_MIN):
    return ("Inputs: 12 image crops: the horizon band of the 6 surround-view cameras of the previous frame (0.5 s "
            "earlier), then of the current frame, each in order front, front-left, front-right, back-left, back, "
            "back-right (if the previous frame is missing the current frame is repeated). Each crop keeps the full "
            "image width; its pixel rows in the original 1600x900 image are given below.\n"
            f"Answer in exactly one line with a fixed number of tokens. Far: exactly {m} slots for objects farther than "
            f"{far_min:.0f}m and within 55m from the ego (most relevant first chosen as: in the ego path, approaching "
            "the ego, then nearest), listed nearest first; then empty slots <none> followed by "
            f"{FAR_SLOT - 1} <_>. A slot is <class><sector><x><y><length><width><heading><motion>: x, y = signed centre "
            "position in metres of the current frame (+x = right, +y = ahead), fixed-width SDD.D; length, width DD.D; "
            "heading <hF><hFR><hR><hBR><hB><hBL><hL><hFL> (<na> for traffic cones); motion = <static> or the direction "
            "sector of motion, followed by the speed DD.D m/s; unknown = <na><_><_><_><_>. Classes: <car><truck><bus>"
            "<trailer><cv><ped><moto><bike><cone><barrier>. Sectors (clockwise from front): <F><FR><R><BR><B><BL><L><FL>.")


def crop_rows_line(rows_cur):
    """현재 프레임 6 캠 띠의 원본 행 범위(고정폭 4 자리 — 토큰 수 고정). rows_cur = [(top, bottom)]*6."""
    names = ("front", "front-left", "front-right", "back-left", "back", "back-right")
    return "Crop rows: " + ", ".join(f"{n} {a:04d}-{b:04d}" for n, (a, b) in zip(names, rows_cur)) + "."


assert len(SPECIAL_TOKENS) == len(set(SPECIAL_TOKENS))
assert FAR_SLOT == 1 + 1 + 5 + 5 + 4 + 4 + 1 + 5
