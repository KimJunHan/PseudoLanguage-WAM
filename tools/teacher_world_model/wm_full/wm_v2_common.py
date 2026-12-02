# 수정(2026-11-26): 사용자 결정 "본 교사는 한 형식으로 통합 = PCG v2(n=K, 왼→오) + W 운동 접미사, 두 프레임 입력" — 새 파일.
"""통합 형식(FORMAT = pcgv2_wm).
답 = 'n=K' 줄 + K 줄. 줄 = PCG v1 한 줄(pcg_common.LINE_RE) + W 접미사(' v(..) a(..) w(..)', wm_common.suffix).
줄 순서 = PCG v2 규칙(3D 중심 영상 u 오름차순, 같으면 깊이 — pcg_common_v2.objects_for_cam). 물체 없음 = 'n=0'.
프롬프트 = W 두 프레임 문장(대상·좌표·운동 정의 그대로) + PCG v2 의 개수·순서 지시. 한 장(이전 영상 없음)·조건(WA) 변형도 W 와 같은 규칙.
v1 도구는 고치지 않고 가져다 쓴다(tools/teacher_geom_pilot/pcg_common.py, tools/teacher2b_geom/pcgv2/pcg_common_v2.py, wm_pilot/wm_common.py).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in ("tools/teacher_world_model/wm_pilot", "tools/teacher_geom_pilot", "tools/teacher2b_geom/pcgv2"):
    sys.path.insert(0, str(ROOT / p))
import pcg_common as P1  # noqa: E402
import pcg_common_v2 as P2  # noqa: E402
import wm_common as W  # noqa: E402

FORMAT = "pcgv2_wm"
_OLD = ("whose 3D center is visible and lies within 55 m of the ego vehicle, nearest first, one per line. For each")
_NEW = ("whose 3D center is visible and lies within 55 m of the ego vehicle. First write n=<number of such objects>. Then list "
        "exactly that many objects, one per line, from left to right in the current image. For each")
_OLD_END = "Answer 'none' if there is no such object."
_NEW_END = "Write n=0 if there is no such object."
assert _OLD in W.PROMPT_2F and _OLD in W.PROMPT_1F and W.PROMPT_2F.endswith(_OLD_END)
PROMPT_2F = W.PROMPT_2F.replace(_OLD, _NEW).replace(_OLD_END, _NEW_END)
PROMPT_1F = W.PROMPT_1F.replace(_OLD, _NEW).replace(_OLD_END, _NEW_END)
assert PROMPT_2F != W.PROMPT_2F and "nearest first" not in PROMPT_2F + PROMPT_1F and "'none'" not in PROMPT_2F + PROMPT_1F

objects_for_cam = P2.objects_for_cam          # v1 과 같은 물체 집합, u 순서


def format_answer(objs, suffixes):
    """objs: objects_for_cam 순서, suffixes: 같은 길이의 W 접미사 문자열."""
    assert len(objs) == len(suffixes)
    head = f"n={len(objs)}"
    if not objs:
        return head
    return head + "\n" + "\n".join(P1.format_answer([o]) + s for o, s in zip(objs, suffixes))


def parse_answer(text):
    """반환 (objs, n_bad_lines, n_declared). objs = W.parse_answer 와 같은 dict(cls,b,c,d,v,a,w).
    첫 줄이 n=K 가 아니면 n_declared=None(물체 줄이면 물체로 채점, 아니면 형식 오류 1). 선언과 줄 수가 달라도 적힌 줄은 모두 채점."""
    lines = [ln.strip() for ln in text.strip().split("\n")] if text.strip() else []
    nd = None
    if lines and P2.COUNT_RE.match(lines[0]):
        nd = int(P2.COUNT_RE.match(lines[0]).group(1)); lines = lines[1:]
    if not lines:
        return [], 0, nd
    objs, bad = W.parse_answer("\n".join(lines))
    return objs, bad, nd


def build_prompt(cam, has_prev, cond=None):
    p = (PROMPT_2F if has_prev else PROMPT_1F).format(cam=P1.CAM_TEXT[cam])
    if cond is not None:
        p = p + "\n" + W.COND_INSTRUCTION + "\n" + cond
    return p
