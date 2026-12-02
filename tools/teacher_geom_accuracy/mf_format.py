# 수정(2026-12-01): 사용자 지시 "교사 SFT 파일럿 = 다중 프레임(4 장) 입력 + 그라운딩 우선 출력" — 새 파일(형식·정답·파서·복원).
"""다중 프레임 카메라별 접지(MF-PCG) 답 형식. 문서 docs/teacher_geom_accuracy_20261201.md §2.2.

행 = (표본, 카메라). 입력 영상 = 같은 카메라의 [t−1.5 s, t−1.0 s, t−0.5 s, t] 키프레임 4 장(4F) 또는 [t] 1 장(1F).
답(PCG v2 의 개수 먼저·u 순서 그대로, 줄 끝에 궤적·속도 접미사):
  n=K
  <|object_ref_start|>car<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> c(u,v) d23.4 h1(u,v)d22.9 h2(na) h3(u,v)d21.8 v(+01.2,-03.4)
  - 앞부분 = 현재 영상의 2D 상자(0–1000) → 3D 중심 투영점 c → 광축 깊이 d (그라운딩 먼저, pcg_common.LINE_RE 와 같은 문자열).
  - hk = 같은 물체(instance)의 k·0.5 s 전 3D 중심을 '그 시각 같은 카메라 영상'에 투영한 점(u,v)과 그 카메라 광축 깊이.
         그 시각 키프레임이 없거나(장면 시작부), 그 물체 주석이 없거나, 중심이 그 영상 밖·카메라 뒤면 hk(na).
  - v = 라이다(현재) 프레임 지면 속도(m/s, nuScenes gt_velocity). 미상이면 v(na).
x,y 는 언어 모델이 쓰지 않는다 — c,d 와 보정 행렬(내부·외부)로 코드가 복원(lift). 속도 추정은 둘:
  v_direct = 답의 v, v_geo = [hk 들 + 현재]를 각 시각의 카메라 보정·자차 자세로 전역 좌표에 올린 뒤 시간 최소제곱 기울기(≥ 2 점).
장면 시작부(이전 키프레임 없음): skip 하지 않는다. 영상 수는 4 장 고정, 없는 자리는 가장 이른 실재 프레임을 반복하고
  프롬프트의 유효성 표시에 'unavailable' 로 적는다. 그 자리의 hk 정답은 na(입력과 결정적으로 일치 → 학습 가능한 규칙).
"""
import re
import sys
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/teacher_geom_pilot", "tools/teacher2b_geom/pcgv2"):
    sys.path.insert(0, str(ROOT / p))
import pcg_common as P1  # noqa: E402
import pcg_common_v2 as P2  # noqa: E402

FORMAT = "mf_pcg_v1"
PIXELS = 448 * 812           # W·PCG 시험판과 같은 화소 예산(영상당 464 시각 토큰)
N_PAST = 3
DT_LABEL = ("1.5 s ago", "1.0 s ago", "0.5 s ago", "now")
CAMS = P1.CAMS

_H_RE = re.compile(r" h([123])\((na|\d{1,4},\d{1,4})\)(?:d(\d{1,2}\.\d))?")
_TAIL_RE = re.compile(r"((?: h[123]\((?:na|\d{1,4},\d{1,4})\)(?:d\d{1,2}\.\d)?){3}) v\((na|[+-]\d\d\.\d,[+-]\d\d\.\d)\)$")

PROMPT_HEAD_4F = ("These are four images from the {cam} camera of a car's surround-view rig, in time order: taken 1.5 s ago, "
                  "1.0 s ago, 0.5 s ago, and now. Frame availability: {avail}. An unavailable frame repeats the earliest available one.")
PROMPT_HEAD_1F = ("This is the current image from the {cam} camera of a car's surround-view rig. Earlier frames are not provided.")
PROMPT_BODY = ("{ego} In the current image, consider every car, truck, construction vehicle, bus, trailer, barrier, motorcycle, bicycle, "
               "pedestrian and traffic cone whose 3D center is visible and lies within 55 m of the ego vehicle. First write n=<number of "
               "such objects>. Then list exactly that many objects, one per line, from left to right in the current image. For each "
               "object give its 2D box, the image position c(u,v) of its 3D box center (both in 0-1000 coordinates of the current image) "
               "and the depth d of the 3D center along the camera axis in meters with one decimal; then, for 0.5 s, 1.0 s and 1.5 s ago "
               "(h1, h2, h3), the image position of the same object's 3D center in this camera's image of that time and its depth, or "
               "na if that frame is unavailable or the object was not visible in it; then its velocity v(vx,vy) over the ground in m/s "
               "in the current ego frame (x right, y forward). Write n=0 if there is no such object.")


def ego_text(info):
    es = np.asarray(info["ego_status"], float)
    return f"Ego speed {es[6]:.1f} m/s, yaw rate {es[5]:+.2f} rad/s."


def build_prompt(cam, info, avail=None, n_frames=4):
    if n_frames == 1:
        head = PROMPT_HEAD_1F.format(cam=P1.CAM_TEXT[cam])
    else:
        av = ", ".join(f"{lab} {'available' if ok else 'unavailable'}" for lab, ok in zip(DT_LABEL, avail))
        head = PROMPT_HEAD_4F.format(cam=P1.CAM_TEXT[cam], avail=av)
    return head + " " + PROMPT_BODY.format(ego=ego_text(info))


def img_path(info, cam):
    p = info["cams"][cam]["data_path"]
    return str(ROOT / p[2:]) if p.startswith("./") else p


def frame_images(chain, cam):
    """chain = [cur, t−1, t−2, t−3] info 또는 None. 반환 (영상 경로 4 개 [t−3, t−2, t−1, t], 유효성 4 개)."""
    seq = [chain[3], chain[2], chain[1], chain[0]]
    avail = [s is not None for s in seq]
    first = next(s for s in seq if s is not None)
    imgs = [img_path(s if s is not None else first, cam) for s in seq]
    return imgs, avail


# ------------------------------------------------------------------ 좌표
def lidar2global(info):
    Re = Quaternion(info["ego2global_rotation"]).rotation_matrix
    Rl = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    return Re @ Rl, Re @ np.asarray(info["lidar2ego_translation"], float) + np.asarray(info["ego2global_translation"], float)


def project(p_lidar, info, cam):
    """라이다(info 의 라이다) 3D 점 → (u1000, v1000, depth) 또는 None(영상 밖·카메라 뒤)."""
    c = info["cams"][cam]
    K = np.asarray(c["cam_intrinsic"], float)
    pc = P1.to_cam(np.asarray(p_lidar, float), c)[0]
    if pc[2] < P1.MIN_DEPTH:
        return None
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    if not (0 <= u < P1.IMG_W and 0 <= v < P1.IMG_H) or pc[2] > P1.MAX_DEPTH:
        return None
    return P1.norm1000(u, P1.IMG_W), P1.norm1000(v, P1.IMG_H), round(float(pc[2]), 1)


def lift_uvd(u, v, d, info, cam):
    c = info["cams"][cam]
    K = np.asarray(c["cam_intrinsic"], float)
    x = u / 1000.0 * P1.IMG_W; y = v / 1000.0 * P1.IMG_H
    return P1.to_lidar(np.array([[(x - K[0, 2]) * d / K[0, 0], (y - K[1, 2]) * d / K[1, 1], d]]), c)[0]


def to_cur_lidar(p_lidar_k, info_k, info_cur):
    Rk, tk = lidar2global(info_k); Rc, tc = lidar2global(info_cur)
    return (Rk @ p_lidar_k + tk - tc) @ Rc


# ------------------------------------------------------------------ 정답
def gt_objects(chain, cam):
    """현재 표본·카메라의 정답 물체(PCG v2 대상·순서) + 궤적 hk + 속도."""
    info = chain[0]
    objs = P2.objects_for_cam(info, cam)
    inst = np.asarray(info["instance_inds"])
    gv = np.asarray(info["gt_velocity"], float)
    for o in objs:
        j = o["box_index"]; iid = inst[j]
        hs = []
        for k in (1, 2, 3):
            ik = chain[k]
            h = None
            if ik is not None:
                ii = np.nonzero(np.asarray(ik["instance_inds"]) == iid)[0]
                if len(ii) == 1:
                    h = project(np.asarray(ik["gt_boxes"])[ii[0], :3], ik, cam)
                elif len(ii) > 1:
                    raise ValueError(f"{ik['token']}: instance {iid} 중복")
            hs.append(h)
        o["h"] = hs
        v = gv[j]
        o["v"] = None if not np.isfinite(v).all() else (round(float(v[0]), 1) + 0.0, round(float(v[1]), 1) + 0.0)
        if o["v"] is not None and max(abs(o["v"][0]), abs(o["v"][1])) > 99.9:
            raise ValueError(f"속도 범위 밖 {v}")
    return objs


def _h_txt(k, h):
    return f" h{k}(na)" if h is None else f" h{k}({h[0]},{h[1]})d{h[2]:.1f}"


def _v_txt(v):
    return " v(na)" if v is None else f" v({v[0]:+05.1f},{v[1]:+05.1f})"


def format_answer(objs):
    head = f"n={len(objs)}"
    if not objs:
        return head
    lines = [P1.format_answer([o]) + "".join(_h_txt(k + 1, h) for k, h in enumerate(o["h"])) + _v_txt(o["v"]) for o in objs]
    return head + "\n" + "\n".join(lines)


def parse_answer(text):
    """반환 (objs, n_bad, n_declared). obj = dict(cls,b,c,d,h=[(u,v,d)|None]*3, v=(vx,vy)|None). 틀린 줄은 세기만."""
    lines = [ln.strip() for ln in text.strip().split("\n")] if text.strip() else []
    nd = None
    if lines and P2.COUNT_RE.match(lines[0]):
        nd = int(P2.COUNT_RE.match(lines[0]).group(1)); lines = lines[1:]
    objs, bad = [], 0
    for ln in lines:
        m = _TAIL_RE.search(ln)
        if not m:
            bad += 1; continue
        base, b2 = P1.parse_answer(ln[:m.start()])
        if b2 or len(base) != 1:
            bad += 1; continue
        o = base[0]
        hs = [None] * 3; ok = True; seen = []
        for hm in _H_RE.finditer(m.group(1)):
            k = int(hm.group(1)); seen.append(k)
            if hm.group(2) == "na":
                if hm.group(3) is not None:
                    ok = False
                continue
            if hm.group(3) is None:
                ok = False; continue
            u, v = map(int, hm.group(2).split(","))
            if max(u, v) > 1000:
                ok = False; continue
            hs[k - 1] = (u, v, float(hm.group(3)))
        if not ok or seen != [1, 2, 3]:
            bad += 1; continue
        o["h"] = hs
        o["v"] = None if m.group(2) == "na" else tuple(float(x) for x in m.group(2).split(","))
        objs.append(o)
    return objs, bad, nd


# ------------------------------------------------------------------ 3D 복원·속도·병합
def lift_objects(objs, chain, cam):
    """답 물체 → 현재 라이다 프레임 x,y + v_direct + v_geo. chain[k] 가 없으면 그 hk 는 쓰지 않는다."""
    info = chain[0]
    out = []
    for o in objs:
        p0 = lift_uvd(o["c"][0], o["c"][1], o["d"], info, cam)
        ts = [info["cams"][cam]["timestamp"] / 1e6]; ps = [p0[:2]]
        for k in (1, 2, 3):
            h = o["h"][k - 1]; ik = chain[k]
            if h is None or ik is None:
                continue
            pk = to_cur_lidar(lift_uvd(h[0], h[1], h[2], ik, cam), ik, info)
            ts.append(ik["cams"][cam]["timestamp"] / 1e6); ps.append(pk[:2])
        vg = None
        if len(ts) >= 2:
            t = np.array(ts) - ts[0]; X = np.array(ps)
            A = np.stack([t, np.ones_like(t)], 1)
            coef = np.linalg.lstsq(A, X, rcond=None)[0]
            vg = (float(coef[0, 0]), float(coef[0, 1]))   # 현재 라이다 축 기준(위치를 현재 라이다로 옮긴 뒤 맞춤 → 전역 속도의 회전과 같음)
        out.append(dict(cls=o["cls"], x=float(p0[0]), y=float(p0[1]), v_direct=o["v"], v_geo=vg, n_track=len(ts), cam=cam))
    return out


def merge(per_cam_objs, vkey):
    """카메라 겹침 중복: 같은 클래스·BEV 1.5 m 안·다른 카메라 → 평균(pcg_common.merge_cams 와 같은 규칙). 속도는 유효 값 평균."""
    objs = [o for lst in per_cam_objs for o in lst]
    if not objs:
        return []
    P = np.array([[o["x"], o["y"]] for o in objs]); cls = np.array([o["cls"] for o in objs]); cam = np.array([o["cam"] for o in objs])
    used = np.zeros(len(objs), bool); out = []
    for i in np.argsort(np.hypot(P[:, 0], P[:, 1]), kind="stable"):
        if used[i]:
            continue
        grp = [i]; used[i] = True
        for j in np.argsort(np.hypot(P[:, 0], P[:, 1]), kind="stable"):
            if used[j] or cls[j] != cls[i] or cam[j] in {cam[g] for g in grp}:
                continue
            if np.hypot(*(P[j] - P[i])) <= P1.MERGE_DIST:
                grp.append(j); used[j] = True
        vs = [objs[g][vkey] for g in grp if objs[g][vkey] is not None]
        v = tuple(np.mean(vs, 0)) if vs else None
        out.append(dict(cls=str(cls[i]), x=float(P[grp, 0].mean()), y=float(P[grp, 1].mean()), v=v,
                        moving=None if v is None else bool(np.hypot(*v) >= 0.5)))
    return out
