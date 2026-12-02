# 수정(2026-11-26): 사용자 지시(2B 3D 기하 개선 — 반복 생성 근본 수정) — 새 파일. PCG v2 답 형식.
"""pcg_common(v1)과 같은 대상·같은 한 줄 형식. 바뀐 것 두 가지(docs/teacher2b_geometry_options_20261126.md §4.1 관문 A 처방):
  (1) 첫 줄 `n=K` — 그 캠에 적을 물체 수(멈춤 조건을 명시적으로 학습). 물체가 없으면 답 = "n=0".
  (2) 줄 순서 = 3D 중심 영상 투영 u(왼→오) 오름차순(같으면 깊이) — v1 의 깊이 순은 연속 줄이 영상에서 멀리 떨어져(중앙 168/1000)
      '같은 클래스·깊이 비감소' 사슬이 순서 규칙을 지키는 쉬운 끌개가 됐다. u 순이면 다음 줄이 영상에서 가까운 물체(중앙 72).
한 줄 형식·3D 복원(lift)·병합(merge_cams)·LINE_RE 는 v1 그대로 → 운동 접미사를 줄 끝에 붙이는 확장과 호환."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "teacher_geom_pilot"))   # = tools/teacher_geom_pilot
from pcg_common import (CAM_TEXT, CAMS, CLASSES, IMG_H, IMG_W, INV_NAME, LINE_RE, MAX_DEPTH, MERGE_DIST, MIN_DEPTH,  # noqa: F401,E402
                        NAME, OBJ_RANGE, box_center, box_corners, lift, merge_cams, norm1000, to_cam, to_lidar)
from pcg_common import objects_for_cam as _objects_for_cam_v1  # noqa: E402

FORMAT = "pcg_v2_countfirst_uorder"
PROMPT = ("This is the {cam} camera image of a car's surround-view rig. Consider every car, truck, construction vehicle, bus, "
          "trailer, barrier, motorcycle, bicycle, pedestrian and traffic cone whose 3D center is visible in this image "
          "and lies within 55 m of the ego vehicle. First write n=<number of such objects>. Then list exactly that many objects, "
          "one per line, from left to right in the image. For each object give its 2D box, the image position c(u,v) of its "
          "3D box center (both in 0-1000 image coordinates) and the depth d of the 3D center along the camera axis in meters "
          "with one decimal. Write n=0 if there is no such object.")
COUNT_RE = re.compile(r"^n=(\d{1,3})$")


def objects_for_cam(info, cam_name):
    objs = _objects_for_cam_v1(info, cam_name)
    objs.sort(key=lambda o: (o["c"][0], o["depth"]))
    return objs


def format_answer(objs):
    head = f"n={len(objs)}"
    if not objs:
        return head
    return head + "\n" + "\n".join(
        f"<|object_ref_start|>{NAME[o['cls']]}<|object_ref_end|><|box_start|>({o['b'][0]},{o['b'][1]}),"
        f"({o['b'][2]},{o['b'][3]})<|box_end|> c({o['c'][0]},{o['c'][1]}) d{o['d']:.1f}" for o in objs)


def parse_answer(text, with_count=False):
    """반환 (objs, n_bad_lines[, n_declared]). 첫 줄이 n=K 가 아니면 n_declared=None, 그 줄도 형식 오류로 센다.
    선언 개수와 실제 줄 수가 달라도 적힌 줄은 모두 채점한다(개수 불일치는 따로 보고)."""
    lines = [ln.strip() for ln in text.strip().split("\n")] if text.strip() else []
    objs, bad, nd = [], 0, None
    if lines and COUNT_RE.match(lines[0]):
        nd = int(COUNT_RE.match(lines[0]).group(1)); lines = lines[1:]
    elif lines and not LINE_RE.match(lines[0]):
        bad += 1; lines = lines[1:]   # 첫 줄이 개수 줄도 물체 줄도 아니면 형식 오류
    # 수정(검토 D): 첫 줄이 물체 줄이면(개수 줄 누락) 물체로 채점하고, 누락은 n_declared=None 으로 따로 센다
    for ln in lines:
        m = LINE_RE.match(ln)
        if not m or m.group(1) not in INV_NAME:
            bad += 1
            continue
        g = [int(m.group(k)) for k in range(2, 8)]
        if max(g) > 1000:
            bad += 1
            continue
        objs.append(dict(cls=INV_NAME[m.group(1)], b=tuple(g[:4]), c=tuple(g[4:6]), d=float(m.group(8))))
    return (objs, bad, nd) if with_count else (objs, bad)
