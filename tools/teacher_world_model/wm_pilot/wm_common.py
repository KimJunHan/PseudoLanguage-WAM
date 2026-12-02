# 수정(2026-11-26): 사용자 지시 "2B 세계 모델 SFT 사전 시험(두 프레임 입력, 물체별 속도·가속·요 각속도)" — 새 파일. 공통 모듈.
"""답 형식 = PCG 한 줄(tools/teacher_geom_pilot/pcg_common, 카메라별 접지 — 다른 에이전트의 반복 수정이 들어오면 그대로 받도록 줄 앞부분은 그대로)
+ 운동 접미사 ` v(SDD.D,SDD.D) a(SD.D) w(SD.DD)`:
  v = 라이다 BEV 속도(m/s, +x 오른쪽, +y 전방), a = 진행 방향 가속(m/s²), w = 요 각속도(rad/s, 반시계 +).
  미상: 속도 없음 → `v(na) a(na) w(na)`, 미래 3 s 불완전 → `v(..) a(na) w(na)`.
운동 모델(정답 맞춤·채점 공통, 결정적): CTRA — θ0 = atan2(vy, vx)(|v| = 0 이면 +y), 속력 s(t) = max(0, |v| + a t), θ(t) = θ0 + w t,
  0.05 s 적분. a·w 정답 = 찍힌 v(0.1 m/s 양자화)를 고정하고 GT 미래 0.5..3 s 6 점에 맞춘 최소제곱(격자 → 세밀 격자) 뒤 0.1 / 0.01 양자화.
  표현 한계(맞춤 잔차)는 '정답 CTRA 하한'으로 따로 보고한다.
"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import pcg_common as P  # noqa: E402

T_EVAL = np.arange(1, 7) * 0.5          # 0.5..3.0 s
DT = 0.05
A_LIM, W_LIM = 9.9, 9.99
# 맞춤 정칙화(m² 단위, 6 점 제곱오차 합에 더함): 정지 물체(속력 0 에서 a ≤ 0·w 가 위치에 영향 없음)처럼 식별되지 않는 a·w 를 0 으로 —
#   정칙화가 없으면 같은 오차의 임의 값(예: a −8.3, w −1.55)이 정답이 되어 학습 잡음이 된다(2026-11-26 자료 점검에서 발견).
REG_A, REG_W = 1e-2, 1e-1   # 11:1x 강화: 1e-3/1e-2 에서는 0.1 m/s 정지 물체의 위치 떨림이 w ±1.5 로 맞춰졌다(평가 정답 2,974 줄)

PROMPT_2F = ("These are two images from the {cam} camera of a car's surround-view rig: the first was taken 0.5 s ago, the second now. "
             "In the current image, list every car, truck, construction vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian "
             "and traffic cone whose 3D center is visible and lies within 55 m of the ego vehicle, nearest first, one per line. For each "
             "object give its 2D box, the image position c(u,v) of its 3D box center (both in 0-1000 image coordinates of the current "
             "image) and the depth d of the 3D center along the camera axis in meters with one decimal, then its motion: velocity "
             "v(vx,vy) over the ground in m/s, expressed in the ego frame (x right, y forward), acceleration a along its heading in m/s^2 and yaw rate w in rad/s "
             "(counter-clockwise positive) over the next 3 s. Answer 'none' if there is no such object.")
PROMPT_1F = PROMPT_2F.replace("These are two images from the {cam} camera of a car's surround-view rig: the first was taken 0.5 s ago, "
                              "the second now. In the current image,",
                              "This is the {cam} camera image of a car's surround-view rig (the previous frame is unavailable). In this image,")
assert PROMPT_1F != PROMPT_2F
COND_INSTRUCTION = ("Condition: the ego vehicle will follow the given ego plan. Predict every object's motion as it would unfold under "
                    "that ego motion. If the plan is unavailable, predict the most likely motion.")
PLAN_DROPPED = "Ego plan: unavailable."
COND_DROP = 0.5

_SUF_RE = re.compile(r" v\((na|[+-]\d\d\.\d,[+-]\d\d\.\d)\) a\((na|[+-]\d\.\d)\) w\((na|[+-]\d\.\d\d)\)$")


def _r(v, nd):
    return round(float(v), nd) + 0.0          # −0.0 → +0.0 (common_v2._sn 와 같은 규칙)


def _sn(v):
    return f"{_r(v, 1):+05.1f}"


def rollout(v, a, w, T=T_EVAL, dt=DT):
    """v (N,2), a (N,), w (N,) → (N, len(T), 2) 현재 위치 기준 누적 변위. a/w 가 (N,G) 면 (N,G,len(T),2)."""
    v = np.asarray(v, np.float64); a = np.asarray(a, np.float64); w = np.asarray(w, np.float64)
    sp0 = np.hypot(v[:, 0], v[:, 1])
    th0 = np.where(sp0 > 0, np.arctan2(v[:, 1], v[:, 0]), np.pi / 2)
    extra = a.shape[1:] if a.ndim > 1 else ()
    sp0 = sp0.reshape((-1,) + (1,) * len(extra)); th0 = th0.reshape(sp0.shape)
    n = int(round(T[-1] / dt))
    keep = {int(round(t / dt)): k for k, t in enumerate(T)}
    x = np.zeros(np.broadcast_shapes(sp0.shape, a.shape)); y = np.zeros_like(x)
    out = np.zeros(x.shape + (len(T), 2))
    for i in range(1, n + 1):
        tm = (i - 0.5) * dt                                   # 중점 규칙
        s = np.maximum(0.0, sp0 + a * tm); th = th0 + w * tm
        x = x + s * np.cos(th) * dt; y = y + s * np.sin(th) * dt
        if i in keep:
            out[..., keep[i], 0] = x; out[..., keep[i], 1] = y
    return out


def fit_ctra(v, fut, chunk=256, mask=None):
    """찍힌 v (N,2) 고정, GT 누적 변위 fut (N,6,2) 에 a·w 최소제곱(+ 작은 정칙화). 반환 a (N,), w (N,), 잔차 3 s (N,)."""
    v = np.asarray(v, np.float64); fut = np.asarray(fut, np.float64)
    N = len(v)
    # 수정(2026-11-26): 검토 A M2 — 앞쪽 연속 유효 미래만으로 맞춘다(mask (N,6), 없으면 전부 유효)
    mask = np.ones(fut.shape[:2], bool) if mask is None else np.asarray(mask, bool)
    fut = np.where(mask[..., None], fut, 0.0)
    A0 = np.arange(-8.0, 5.0001, 0.25); W0 = np.arange(-1.5, 1.5001, 0.05)
    aa, ww = np.meshgrid(A0, W0, indexing="ij"); aa = aa.ravel(); ww = ww.ravel()
    A_out = np.zeros(N); W_out = np.zeros(N)
    for s in range(0, N, chunk):
        e = slice(s, min(N, s + chunk)); n = e.stop - e.start
        r = rollout(v[e], np.broadcast_to(aa, (n, len(aa))), np.broadcast_to(ww, (n, len(ww))))
        mk = mask[e][:, None, :, None]
        err = (((r - fut[e][:, None]) ** 2) * mk).sum((-1, -2)) + REG_A * aa ** 2 + REG_W * ww ** 2
        b = err.argmin(1); a1 = aa[b]; w1 = ww[b]
        # 세밀 격자(±0.25 / ±0.05 안, 0.1 / 0.01 — 최종 양자화와 같은 간격)
        da = np.arange(-0.3, 0.3001, 0.1); dw = np.arange(-0.05, 0.05001, 0.01)
        ga, gw = np.meshgrid(da, dw, indexing="ij"); ga = ga.ravel(); gw = gw.ravel()
        a2 = np.round(np.clip(a1[:, None] + ga, -A_LIM, A_LIM), 1); w2 = np.round(np.clip(w1[:, None] + gw, -W_LIM, W_LIM), 2)
        r2 = rollout(v[e], a2, w2)
        err2 = (((r2 - fut[e][:, None]) ** 2) * mk).sum((-1, -2)) + REG_A * a2 ** 2 + REG_W * w2 ** 2
        b2 = err2.argmin(1)
        A_out[e] = a2[np.arange(n), b2]; W_out[e] = w2[np.arange(n), b2]
    last = mask.sum(1) - 1
    rr = rollout(v, A_out, W_out)
    res = np.linalg.norm(rr[np.arange(N), last] - fut[np.arange(N), last], axis=-1)   # 마지막 유효 시점 잔차
    return A_out, W_out, res


def gt_motion(info, j):
    """GT 상자 j → (v (2,) 찍힌 값 또는 None, fut (6,2) 누적 또는 None)."""
    v = np.asarray(info["gt_velocity"], float)[j]
    if not np.isfinite(v).all():
        return None, None
    vq = np.array([round(float(v[0]), 1), round(float(v[1]), 1)])
    if np.abs(vq).max() > 99.9:
        raise ValueError(f"속도 범위 밖 {v}")
    F = np.asarray(info["gt_agent_fut_trajs"], float)[j]; M = np.asarray(info["gt_agent_fut_masks"])[j]
    fut = F[:6].cumsum(0) if (M[:6] == 1).all() else None
    return vq, fut


MIN_FUT_PTS = 2   # 검토 A M2: a·w 정답은 앞쪽 연속 유효 미래 ≥ 2 점(≥ 1 s)이면 만든다(3 s 완전일 필요 없음)


def gt_motion_prefix(info, j):
    """반환 (vq 또는 None, fut (6,2) 누적(무효 칸 0), mask (6,) — 앞쪽 연속 유효)."""
    v = np.asarray(info["gt_velocity"], float)[j]
    F = np.asarray(info["gt_agent_fut_trajs"], float)[j]; M = np.asarray(info["gt_agent_fut_masks"])[j]
    n = 0
    while n < 6 and M[n] == 1:
        n += 1
    mask = np.arange(6) < n
    fut = np.where(mask[:, None], F[:6].cumsum(0), 0.0)
    if not np.isfinite(v).all():
        return None, fut, mask
    vq = np.array([round(float(v[0]), 1), round(float(v[1]), 1)])
    if np.abs(vq).max() > 99.9:
        raise ValueError(f"속도 범위 밖 {v}")
    return vq, fut, mask


def suffix(vq, a, w):
    if vq is None:
        return " v(na) a(na) w(na)"
    vs = f"v({_sn(vq[0])},{_sn(vq[1])})"
    if a is None:
        return f" {vs} a(na) w(na)"
    return f" {vs} a({_r(a, 1):+.1f}) w({_r(w, 2):+.2f})"


def parse_answer(text):
    """반환 (objs, n_bad_lines). objs = pcg_common 형식 dict + v (2,)|None, a, w (float|None). 형식이 틀린 줄은 세기만(그 물체 없음)."""
    text = text.strip()
    if text == "none":
        return [], 0
    objs, bad = [], 0
    for ln in text.split("\n"):
        ln = ln.strip()
        m = _SUF_RE.search(ln)
        if not m:
            bad += 1
            continue
        base, b2 = P.parse_answer(ln[:m.start()])
        if b2 or len(base) != 1:
            bad += 1
            continue
        o = base[0]
        o["v"] = None if m.group(1) == "na" else np.array([float(x) for x in m.group(1).split(",")])
        o["a"] = None if m.group(2) == "na" else float(m.group(2))
        o["w"] = None if m.group(3) == "na" else float(m.group(3))
        objs.append(o)
    return objs, bad


def plan_line(fut3):
    if fut3 is None:
        return PLAN_DROPPED
    return "Ego plan: positions after 1, 2, 3 s " + " ".join(f"{_sn(p[0])},{_sn(p[1])}" for p in fut3) + "."


def build_prompt(cam, has_prev, cond=None):
    """cond: None = 조건 없는 갈래(W), 문자열 = 조건 갈래(WA)의 조건 줄(plan_line 결과)."""
    p = (PROMPT_2F if has_prev else PROMPT_1F).format(cam=P.CAM_TEXT[cam])
    if cond is not None:
        p = p + "\n" + COND_INSTRUCTION + "\n" + cond
    return p
