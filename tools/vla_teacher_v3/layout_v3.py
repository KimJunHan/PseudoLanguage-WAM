# 수정(2026-12-01): 교사 재생성 v3 — 캐시 폴더별 토큰 위치(정답 시작 기준). v2 laq_cache_layout.py 는 수정하지 않는다.
"""Q1(main) 폴더: v2 와 같은 이름·같은 길이·같은 의미(Objects 8 칸 + Map + Intent/Action) + 새 폴더 'more'.
   detection 168 · tracking 40 · motion 240 · plan 13 · map 68 · action 8  (v2 EXPECTED_COUNTS 와 같음)
   more = (K−8) × 57 (K=16 → 456) — More 줄 칸 토큰 전부(머리말 제외).
Q2(far) 폴더: 'far' = M × 26 (M=16 → 416).
→ 기존 학생 config(7 폴더)는 v3 캐시를 그대로 읽을 수 있다(길이·의미 같음, 값만 새 교사). 'more'·'far' 는
  loading.TEACHER_CACHE_FOLDERS_EXT 끝에 붙여야 한다(가운데 끼우면 type id 가 바뀜 — 학생 단계에서 처리, 설계 §4).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_v3 as C3  # noqa: E402

V2_FOLDERS = ("detection", "tracking", "motion", "map", "plan", "action")
V2_COUNTS = dict(detection=168, tracking=40, motion=240, map=68, plan=13, action=8)
SLOT_FIELDS = (("detection", 0, 21), ("tracking", 21, 26), ("motion", 26, 56), ("plan", 56, 57))


def positions(T):
    """grammar_v3.grammar_table 결과 → {폴더: [위치]}."""
    g = T["groups"]
    if T["qtype"] == "far":
        a, b = g["far"]
        return dict(far=list(range(a, b)))
    pos = {k: [] for k in V2_FOLDERS}
    a, _ = g["objects"]
    for k in range(C3.N_V2_SLOTS):
        s = a + k * C3.SLOT
        for name, x, y in SLOT_FIELDS:
            pos[name] += list(range(s + x, s + y))
    ma, mb = g["map"]
    pos["map"] = list(range(ma, mb))
    pos["plan"] = sorted(pos["plan"] + list(range(mb - 5, mb)))
    pos["action"] = list(range(*g["intent"])) + list(range(*g["action"]))
    pos["more"] = list(range(*g["more"]))
    for k, n in V2_COUNTS.items():
        if len(pos[k]) != n:
            raise RuntimeError(f"{k} {len(pos[k])} != {n}")
    return pos


def v2_equivalent_positions(T, v2_template):
    """v2 템플릿 위치(정답 547 기준) → Q1 위치. Objects 줄 뒤(Map 부터)는 More 줄(머리말 포함) 길이만큼 민다."""
    obj_end = T["groups"]["objects"][1]
    shift = T["groups"]["more"][1] - T["groups"]["hdr_more"][0]
    return {k: [p if p < obj_end else p + shift for p in v] for k, v in v2_template.items()}
