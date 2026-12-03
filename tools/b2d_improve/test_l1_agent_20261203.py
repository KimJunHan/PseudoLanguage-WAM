# 수정(2026-12-03): 새 파일 — L1 에이전트 논리 CPU 시험(CARLA·모델 없음). 가짜 디코더(objects/path_t_first)와 가짜 출력으로
#   상태 기계·좌표 변환·후보 검사·발동 대기·신호등/마주 오는 차 거부·추종 종료를 확인한다.
import io, json, math, os, sys, types
import numpy as np
import torch
R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
sys.path.insert(0, f"{R}/bench2drive/leaderboard/team_code")
# 에이전트 모듈의 무거운 의존(carla 등)을 피하려고 기반 클래스만 가짜로
fake = types.ModuleType("hipad_b2d_laq_teacher_fixlog_agent_20261130")
class _Base: pass
fake.LaQTeacherFixLogAgent = _Base
sys.modules["hipad_b2d_laq_teacher_fixlog_agent_20261130"] = fake
import hipad_b2d_laq_teacher_l1_agent_20261203 as A
fails = []
def check(n, c, m=""):
    print(("PASS " if c else "FAIL ") + n + ("" if c else f" — {m}")); (fails.append(n) if not c else None)

class FakeDec:
    def __init__(self, objs_world, ag): self.ow = objs_world; self.ag = ag; self.fix_last = {}
    def objects(self):
        out = []
        for o in self.ow:
            p = self.ag._to_ego(np.array([o["xy"]]))[0]
            out.append(dict(x=float(p[0]), y=float(p[1]), w=4.5, l=1.9, yaw=math.pi / 2, label=o["label"], conf=0.9,
                            dx=0.0, dy=float(o.get("dy", 0.0))))
        return out
    def path_t_first(self, P):
        return np.array([6] * len(P))

def make(objs_world, centers_x=(), tl=False, pose=(100.0, 50.0, 0.3)):
    ag = A.LaQTeacherL1Agent.__new__(A.LaQTeacherL1Agent)
    ag._l1_on = True; ag._l1 = dict(state="idle", timer=0); ag._l1t = None; ag._l1_f = io.StringIO(); ag.step = 0
    ag._td = dict(pos=np.array([pose[0], pose[1]]), compass=pose[2])
    ow = list(objs_world)
    if tl:
        ow.append(dict(xy=None, label=6))
    ag._pdec = FakeDec([o for o in ow if o["xy"] is not None], ag)
    if tl:
        e, Rm = ag._pose()
        ag._pdec.ow.append(dict(xy=(np.array([[2.0, 30.0]]) @ Rm + e)[0].tolist(), label=6))
    ag._centers_x = centers_x
    return ag

def set_out(ag):
    # 계획 경로: 자차 앞 직진(라이다 좌표), 지도 Center 선: 세계 좌표에 고정된 직선을 자차 좌표로
    ref = np.array([[0.0, 5.0 * i] for i in range(1, 7)], np.float32)
    vecs, scs, lbs = [], [], []
    for cx in ag._centers_x:
        Pw = ag._world_center[cx]
        vecs.append(ag._to_ego(Pw)); scs.append(0.9); lbs.append(3)
    ag._last_out = [dict(img_bbox=dict(plan_spat_5m=torch.tensor(ref), vectors=vecs, scores=np.array(scs), labels=np.array(lbs)))]

def world_lines(ag, xs):
    ag._world_center = {}
    for cx in xs:
        P = np.array([[cx, y] for y in np.arange(-20, 80, 2.0)])
        ag._world_center[cx] = ag._to_world(P)

def run(ag, n, move=False, dt=0.05):
    stop_wp = np.zeros((6, 2), np.float32); stop_sp = np.array([[0, 2.0 * i] for i in range(1, 7)], np.float32)
    drove = 0; traj = []
    for k in range(n):
        ag.step += 1; set_out(ag)
        w, s = ag._l1_step(stop_wp, stop_sp, 0.0 if not move or not drove else 2.5)
        if w is not stop_wp:
            drove += 1
            if move and np.linalg.norm(w[-1]) > 0.1:   # 단순 운동: 공간 경로 첫 점 방향으로 v·dt 이동, 방위도 그쪽으로
                dirv = s[0] / np.linalg.norm(s[0]); e, Rm = ag._pose()
                dw = dirv @ Rm * (2.5 * dt)
                th = ag._td["compass"]; head = math.atan2(dirv[1], dirv[0]) - math.pi / 2
                ag._td["pos"] = np.array([ag._td["pos"][0] + dw[0], ag._td["pos"][1] - dw[1]])
                ag._td["compass"] = th - head * 0.2
                traj.append(ag._to_world(np.zeros((1, 2)))[0])
        if ag._l1["state"] == "idle" and drove and move:
            break
    return drove, traj

# 좌표 왕복
ag = make([])
P = np.random.RandomState(0).randn(20, 2) * 10
check("좌표 왕복", np.allclose(ag._to_ego(ag._to_world(P)), P, atol=1e-9))

# 1 차량 장애물 + 옆 차로 지도 → 200 틱 전 발동 없음, 뒤 3.5 m 발동, 추종 후 종료
ag = make([]); blk_w = ag._to_world(np.array([[0.0, 7.0]]))[0]
ag = make([dict(xy=blk_w.tolist(), label=0)]); world_lines(ag, [-3.5, 3.5, 0.0]); ag._centers_x = [-3.5, 3.5, 0.0]
d1, _ = run(ag, 199)
check("차량: 10 s 전 발동 없음", d1 == 0 and ag._l1["state"] == "idle", ag._l1_f.getvalue()[-300:])
d2, traj = run(ag, 1200, move=True)
ev = [json.loads(l) for l in ag._l1_f.getvalue().splitlines()]
act = [e for e in ev if e["event"] == "activate"]
check("차량: 발동, |d| = 3.5", len(act) == 1 and abs(act[0]["d"]) == 3.5, str(ev[-3:]))
check("0.8·1.6 은 정지 물체 여유로 거부", act and all("static_clear" in t["why"] for t in act[0]["tried"] if abs(t["d"]) < 3), str(act[0]["tried"] if act else ""))
ex = [e for e in ev if e["event"] == "exit"]
check("추종 뒤 done 종료", ex and ex[0]["reason"] == "done", str(ev[-2:]))
if traj:
    tw = np.array(traj); dmin = float(np.min(np.linalg.norm(tw - blk_w, axis=1)))
    check("장애물 중심과 최소 거리 ≥ 2.2 m", dmin >= 2.2, f"{dmin:.2f}")

# 2 지도 없음 → 3.5 거부, 발동 없음
ag = make([dict(xy=blk_w.tolist(), label=0)]); world_lines(ag, []); ag._centers_x = []
run(ag, 260)
ev = [json.loads(l) for l in ag._l1_f.getvalue().splitlines()]
check("지도 없음 → 발동 없음(no_map)", not any(e["event"] == "activate" for e in ev) and any("no_map" in t["why"] for e in ev if e["event"] == "no_candidate" for t in e["tried"]))

# 3 신호등 검출 → 차량 장애물 발동 없음
ag = make([dict(xy=blk_w.tolist(), label=0)], tl=True); world_lines(ag, [-3.5, 3.5]); ag._centers_x = [-3.5, 3.5]
run(ag, 400)
check("신호등 → 발동 없음", ag._l1["state"] == "idle" and "activate" not in ag._l1_f.getvalue())

# 4 콘(정지 소품) → 3 s 뒤 발동
ag = make([dict(xy=blk_w.tolist(), label=5)]); world_lines(ag, [-3.5, 3.5]); ag._centers_x = [-3.5, 3.5]
run(ag, 59); a0 = ag._l1["state"]
run(ag, 2)
check("콘: 3 s 에 발동", a0 == "idle" and ag._l1["state"] == "active")

# 5 마주 오는 차(옆 차로 30 m, 다가옴) → 발동 없음
ag0 = make([]); onc = ag0._to_world(np.array([[-3.5, 30.0], [3.5, 30.0]]))
ag = make([dict(xy=blk_w.tolist(), label=0), dict(xy=onc[0].tolist(), label=0, dy=-20.0), dict(xy=onc[1].tolist(), label=0, dy=-20.0)])
world_lines(ag, [-3.5, 3.5]); ag._centers_x = [-3.5, 3.5]
run(ag, 260)
check("마주 오는 차 → 발동 없음", "activate" not in ag._l1_f.getvalue() and "oncoming" in ag._l1_f.getvalue())
print("FAILS", fails); sys.exit(1 if fails else 0)
