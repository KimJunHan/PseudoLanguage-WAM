# 수정(2026-12-03): 새 파일 — B2D 개선 T24 갈래 공용 에이전트(docs/b2d_improve_prereg_20261203.md §3, 사용자 승인 12-03 "계선안대로하자").
#   기반 = LaQTeacherFixLogAgent(hipad_b2d_laq_teacher_fixlog_agent_20261130.py, F+L·sel 실행과 같은 에이전트, 무수정 상속).
#   하는 일 세 가지:
#   (I) 계측(그림자, 동작 불변, 모든 갈래): 10 틱마다 48 모드 공간 경로(spat_2m)·확률, 디코더 판정(fix_last), 30 m 안 검출 물체를
#       save_path/plan_trace.jsonl 에 남긴다(docs/b2d_closedloop_improve_plan_20261203.md §2.4).
#   (II) L1 옆 후보(L1_ENABLE=1 이고 디코더가 SparsePlanDecoderS1L1 일 때만): 정지 + 계획 정지 + 경로 위 정지 장애물이 T_wait 동안 이어지면
#       배포 계획 경로를 법선 방향으로 평행 이동한 후보(±0.8, ±1.6, ±3.5 m)를 만들고, 재채점과 같은 상자 충돌(3 s)·정지 물체 여유·
#       마주 오는 차·(3.5 m 는) 학생 지도 예측 Center 선 지지를 검사해 가장 작은 이동 후보를 세계 좌표로 고정해 따라간다.
#       PID 입력(plan_speed_5hz 자리, plan_spat_2m 자리)만 바꾼다. 상수는 결과 전 고정(아래 CONST), 고르지 않았다.
#   (III) L1-T(L1T_DIR 지정 시): 교사 의도 머리 확률 p(옆 이동) ≥ 0.5 일 때만 (II) 를 발동하고, 머리가 고른 방향 쪽 후보만 쓴다.
#       L1T_ARM=G(교사) | O(교사 끔 대조, 같은 구조에 교사 경로 없음).
import json
import math
import os
import sys

import numpy as np
import torch

from hipad_b2d_laq_teacher_fixlog_agent_20261130 import LaQTeacherFixLogAgent

_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

CONST = dict(
    v_stop=0.3,            # m/s, 정지 판정
    plan_stop_m=0.5,       # plan_speed_5hz 1.2 s 끝 이동 < 0.5 m 이면 계획 정지
    blk_conf=0.3, blk_static_m=0.5, blk_y=(1.0, 15.0), blk_margin=0.2,
    blk_labels=(0, 1, 2, 4, 5),            # car, van, truck, traffic_sign, traffic_cone ('others' 는 디코더에서 이미 제외)
    wait_ticks_static_prop=60,             # 3 s (표지·콘)
    wait_ticks_vehicle=200,                # 10 s (차량: 신호 대기 행렬과 구분하려고 더 김)
    tl_veto_y=40.0, tl_veto_x=15.0,        # 차량 장애물일 때 40 m 안 신호등 검출이면 발동 안 함
    offsets=(0.8, 1.6, 3.5), map_req_abs=3.5, map_center_label=3, map_score=0.3, map_tol=1.5, map_frac=0.8,
    ramp_in=8.0, hold_after=6.0, ramp_out=10.0, v_bypass=2.5,
    clear_margin=0.3, ego_half_w=0.92, oncoming_x=2.5, oncoming_y=50.0, oncoming_dy=-0.5,
    timeout_ticks=600,     # 30 s
    trace_every=10,
)


def get_entry_point():
    return "LaQTeacherL1Agent"


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _densify(P, step=0.5):
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.concatenate(out)


def _arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _at(P, s_cum, s):
    """경로 P(누적 길이 s_cum) 위 길이 s 지점(넘으면 마지막 방향으로 연장)."""
    s = np.asarray(s, float)
    out = np.stack([np.interp(s, s_cum, P[:, 0]), np.interp(s, s_cum, P[:, 1])], -1)
    over = s > s_cum[-1]
    if over.any():
        d = P[-1] - P[-2]; d = d / max(np.linalg.norm(d), 1e-6)
        out[over] = P[-1] + (s[over] - s_cum[-1])[:, None] * d
    return out


class _OutKeeper:
    def __init__(self, inner, agent):
        self._inner = inner; self._agent = agent

    def __call__(self, *a, **k):
        out = self._inner(*a, **k)
        self._agent._last_out = out
        return out

    def __getattr__(self, n):
        return getattr(self._inner, n)


class LaQTeacherL1Agent(LaQTeacherFixLogAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self._last_out = None; self._td = None
        self.model = _OutKeeper(self.model, self)
        self._l1_dec = hasattr(self._pdec, "objects") and hasattr(self._pdec, "path_t_first")
        self._is_s1l1 = type(self._pdec).__name__ == "SparsePlanDecoderS1L1"
        self._l1_on = os.environ.get("L1_ENABLE", "0") == "1"
        if self._l1_on and not self._is_s1l1:
            raise RuntimeError("L1_ENABLE=1 은 SparsePlanDecoderS1L1 디코더가 필요하다")
        self._trace_f = open(self.save_path / "plan_trace.jsonl", "a")
        self._l1_f = open(self.save_path / "l1.jsonl", "a")
        self._l1 = dict(state="idle", timer=0)
        self._l1t = None
        if os.environ.get("L1T_DIR"):
            sys.path.insert(0, os.path.join(_R, "tools", "b2d_improve"))
            import l1t_online  # noqa: E402
            self._l1t = l1t_online.L1TGate(os.environ["L1T_DIR"], os.environ.get("L1T_ARM", "G"),
                                           int(os.environ.get("L1T_SEED", "0")), self)
        self._l1_f.write(json.dumps(dict(event="setup", l1_on=self._l1_on, decoder=type(self._pdec).__name__,
                                         l1t=(os.environ.get("L1T_DIR"), os.environ.get("L1T_ARM")), const=CONST)) + "\n")
        orig = self.pidcontroller.control_pid
        ag = self

        def control_pid(waypoints, spatial_waypoint=None, speed=None, target=None):
            try:
                w2, s2 = ag._l1_step(waypoints, spatial_waypoint, speed)
            except Exception as e:   # L1 계산 오류는 숨기지 않는다: 기록하고 다시 던진다(경로는 에이전트 오류로 기록됨)
                ag._l1_f.write(json.dumps(dict(event="error", step=int(ag.step), err=repr(e))) + "\n"); ag._l1_f.flush()
                raise
            ag._trace(waypoints, spatial_waypoint, speed, w2 is not waypoints)
            return orig(w2, s2, speed, target)
        self.pidcontroller.control_pid = control_pid

    def tick(self, input_data):
        td = super().tick(input_data)
        self._td = td
        return td

    # ---------------------------------------------------------------- 좌표(에이전트 run_step 과 같은 변환)
    def _pose(self):
        pos = self._td["pos"]; th = self._td["compass"]
        th = 0.0 if np.isnan(th) else float(th)
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return np.array([pos[0], -pos[1]], float), Rm

    def _to_world(self, P):
        e, Rm = self._pose()
        return P @ Rm + e          # Rᵀ p + e (행 벡터)

    def _to_ego(self, Pw):
        e, Rm = self._pose()
        return (Pw - e) @ Rm.T

    # ---------------------------------------------------------------- 계측
    def _trace(self, waypoints, spatial, speed, l1_drove):
        if self.step % CONST["trace_every"]:
            return
        rec = dict(step=int(self.step), speed=float(speed), l1=l1_drove, l1_state=self._l1["state"],
                   fix=getattr(self._pdec, "fix_last", {}))
        o = self._last_out[0]["img_bbox"] if self._last_out else {}
        if "plan_modes" in o:
            rec["modes"] = np.round(o["plan_modes"].numpy(), 2).tolist()
            rec["probs"] = np.round(o["plan_mode_probs"].numpy(), 4).tolist()
        if self._l1_dec:
            rec["objs"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}
                           for d in self._pdec.objects() if math.hypot(d["x"], d["y"]) < 30]
        self._trace_f.write(json.dumps(rec) + "\n")
        if self.step % 200 == 0:
            self._trace_f.flush(); self._l1_f.flush()

    # ---------------------------------------------------------------- L1
    def _ref_path(self):
        o = self._last_out[0]["img_bbox"]
        P = o["plan_spat_5m"].numpy() if "plan_spat_5m" in o else np.array([[0.0, 5.0 * i] for i in range(1, 7)])
        P = np.concatenate([[[0.0, 0.0]], P])
        return _densify(P)

    def _map_centers(self):
        o = self._last_out[0]["img_bbox"]
        if "vectors" not in o:
            return []
        return [_densify(np.asarray(v, float)) for v, sc, lb in zip(o["vectors"], o["scores"], o["labels"])
                if int(lb) == CONST["map_center_label"] and float(sc) >= CONST["map_score"] and len(v) >= 2]

    @staticmethod
    def _lat_ext(ob):
        return 0.5 * (ob["w"] * abs(math.cos(ob["yaw"])) + ob["l"] * abs(math.sin(ob["yaw"])))

    def _blocker(self, ref, s_cum, objs):
        best = None
        for ob in objs:
            if ob["conf"] < CONST["blk_conf"] or ob["label"] not in CONST["blk_labels"]:
                continue
            if math.hypot(ob["dx"], ob["dy"]) >= CONST["blk_static_m"]:
                continue
            if not (CONST["blk_y"][0] <= ob["y"] <= CONST["blk_y"][1]):
                continue
            d = np.linalg.norm(ref - np.array([ob["x"], ob["y"]]), axis=1); i = int(np.argmin(d))
            if d[i] < CONST["ego_half_w"] + self._lat_ext(ob) + CONST["blk_margin"]:
                if best is None or s_cum[i] < best["s"]:
                    best = dict(ob, s=float(s_cum[i]))
        return best

    def _candidate(self, ref, s_cum, d, blk):
        s_hold_end = blk["s"] + 0.5 * max(blk["w"], blk["l"]) + CONST["hold_after"]
        s_end = s_hold_end + CONST["ramp_out"] + 2.0
        s = np.arange(0.0, s_end + 0.25, 0.5)
        base = _at(ref, s_cum, s)
        t = np.gradient(base, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        n = np.stack([-t[:, 1], t[:, 0]], -1)
        # 옆 이동은 장애물 뒷면(blk.s − 반길이) 전에 끝나야 한다: 램프 길이 = clip(뒷면까지 거리, 3, ramp_in) m
        rin = float(np.clip(blk["s"] - 0.5 * max(blk["w"], blk["l"]), 3.0, CONST["ramp_in"]))
        off = d * (_smooth(s / rin) - _smooth((s - s_hold_end) / CONST["ramp_out"]))
        return base + off[:, None] * n, s, s_hold_end

    def _check(self, C, s, s_hold_end, d, objs, centers):
        why = []
        # (1) 정지 물체 여유(후보 전체)
        for ob in objs:
            if math.hypot(ob["dx"], ob["dy"]) >= CONST["blk_static_m"] or ob["conf"] < CONST["blk_conf"]:
                continue
            m = float(np.min(np.linalg.norm(C - np.array([ob["x"], ob["y"]]), axis=1)))
            if m < CONST["ego_half_w"] + self._lat_ext(ob) + CONST["clear_margin"]:
                why.append("static_clear"); break
        # (2) 재채점과 같은 상자 충돌, v_bypass 로 3 s(2 Hz 6 점)
        sc = _arclen(C)
        P2 = _at(C, sc, CONST["v_bypass"] * 0.5 * np.arange(1, 7))
        tf = int(self._pdec.path_t_first(P2[None])[0])
        if tf < 6:
            why.append(f"box_col_t{tf}")
        # (3) 마주 오는 차(|d| ≥ 1.6): 이동 물체가 유지 구간 옆 2.5 m 안, 50 m 안에서 다가옴
        if abs(d) >= 1.6:
            H = C[(s > 3.0) & (s < s_hold_end)]
            if len(H):
                for ob in objs:
                    if math.hypot(ob["dx"], ob["dy"]) < 1.0 or not (0 <= ob["y"] <= CONST["oncoming_y"]) or ob["dy"] > CONST["oncoming_dy"]:
                        continue
                    if float(np.min(np.abs(H[:, 0] - ob["x"]))) < CONST["oncoming_x"]:
                        why.append("oncoming"); break
        # (4) 옆 차로(3.5 m): 학생 지도 Center 선 지지
        if abs(d) >= CONST["map_req_abs"]:
            H = C[(s >= 6.0) & (s <= 20.0)]
            if not centers or len(H) == 0:
                why.append("no_map")
            else:
                allc = np.concatenate(centers)
                frac = float(np.mean([np.min(np.linalg.norm(allc - p, axis=1)) < CONST["map_tol"] for p in H]))
                if frac < CONST["map_frac"]:
                    why.append(f"map_{frac:.2f}")
        return why, tf

    def _l1_step(self, waypoints, spatial, speed):
        if not self._l1_on:
            return waypoints, spatial
        S = self._l1
        objs = self._pdec.objects()
        if S["state"] == "idle":
            stopped = speed < CONST["v_stop"] and float(np.linalg.norm(waypoints[-1])) < CONST["plan_stop_m"]
            ref = self._ref_path(); s_cum = _arclen(ref)
            blk = self._blocker(ref, s_cum, objs) if stopped else None
            veh = blk is not None and blk["label"] in (0, 1, 2)
            if blk is not None and veh and any(ob["label"] == 6 and ob["conf"] >= CONST["blk_conf"] and 0 <= ob["y"] <= CONST["tl_veto_y"]
                                               and abs(ob["x"]) <= CONST["tl_veto_x"] for ob in objs):
                blk = None   # 신호 대기 가능성 — 발동 안 함
            S["timer"] = S["timer"] + 1 if blk is not None else 0
            need = CONST["wait_ticks_vehicle"] if veh else CONST["wait_ticks_static_prop"]
            if blk is None or S["timer"] < need:
                return waypoints, spatial
            sides = None; p = None
            if self._l1t is not None:
                p, side = self._l1t.query()
                if p < 0.5:
                    if S["timer"] % 20 == 0:
                        self._l1_f.write(json.dumps(dict(event="l1t_veto", step=int(self.step), p=p)) + "\n")
                    return waypoints, spatial
                sides = (side,)
            centers = self._map_centers()
            tried = []
            for mag in CONST["offsets"]:
                for sg in (-1.0, 1.0):
                    if sides is not None and sg != sides[0]:
                        continue
                    d = sg * mag
                    C, s, she = self._candidate(ref, s_cum, d, blk)
                    why, tf = self._check(C, s, she, d, objs, centers)
                    tried.append(dict(d=d, why=why, t_first=tf))
                    if not why:
                        S.update(state="active", Cw=self._to_world(C), d=d, start=int(self.step), s_hold_end=float(she),
                                 s_total=float(s[-1]), blk=dict(blk), blk_w=self._to_world(np.array([[blk["x"], blk["y"]]]))[0].tolist())
                        self._l1_f.write(json.dumps(dict(event="activate", step=int(self.step), d=d, blk=blk, tried=tried, p_l1t=p)) + "\n")
                        self._l1_f.flush()
                        return self._drive(waypoints, spatial, objs)
            if S["timer"] % 20 == 0:
                self._l1_f.write(json.dumps(dict(event="no_candidate", step=int(self.step), blk=blk, tried=tried, p_l1t=p)) + "\n")
            return waypoints, spatial
        return self._drive(waypoints, spatial, objs)

    def _drive(self, waypoints, spatial, objs):
        S = self._l1
        C = self._to_ego(S["Cw"]); sc = _arclen(C)
        i = int(np.argmin(np.linalg.norm(C, axis=1))); s0 = sc[i]
        rem = S["s_total"] - s0
        if rem < 2.0 or self.step - S["start"] > CONST["timeout_ticks"]:
            self._l1_f.write(json.dumps(dict(event="exit", step=int(self.step), reason="done" if rem < 2.0 else "timeout",
                                             s0=float(s0), dur=int(self.step - S["start"]))) + "\n")
            self._l1_f.flush()
            self._l1 = dict(state="idle", timer=0)
            return waypoints, spatial
        Cr = C[i:]; scr = sc[i:] - s0
        spat = _at(Cr, scr, 2.0 * np.arange(1, 7)).astype(np.float32)
        temp = _at(Cr, scr, CONST["v_bypass"] * 0.2 * np.arange(1, 7)).astype(np.float32)
        # 매 틱 안전 재검사(앞 3 s 상자 충돌 + 정지 물체 여유 15 m): 위험하면 그 자리 대기(계획 0), 모드는 유지
        P2 = _at(Cr, scr, CONST["v_bypass"] * 0.5 * np.arange(1, 7))
        tf = int(self._pdec.path_t_first(P2[None])[0])
        near = Cr[scr <= 15.0]
        clear = all(float(np.min(np.linalg.norm(near - np.array([ob["x"], ob["y"]]), axis=1))) >= CONST["ego_half_w"] + self._lat_ext(ob) + 0.1
                    for ob in objs if math.hypot(ob["dx"], ob["dy"]) < CONST["blk_static_m"] and ob["conf"] >= CONST["blk_conf"])
        if tf < 6 or not clear:
            temp = np.zeros_like(temp)
            if self.step % 20 == 0:
                self._l1_f.write(json.dumps(dict(event="wait", step=int(self.step), t_first=tf, clear=clear)) + "\n")
        return temp, spat

    def destroy(self):
        for f in (getattr(self, "_trace_f", None), getattr(self, "_l1_f", None)):
            if f is not None:
                f.close()
        super().destroy()
