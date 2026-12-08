# WAM 폐쇄루프 에이전트 — 제어기만 교체: LaQTeacherSparseAgent(학생 + 교사 서버)가 낸 계획(plan_speed_5hz, plan_spat_2m)을
#   B2D PID 대신 rl/pid_track 의 계층 제어(상위 MPC → 하위 PP+PID → 페달 역맵, controllers.Cascade) + 선택 잔차 PPO 로 추종.
#   계획·교사·학생 계산은 기반 run_step 그대로(B2D PID 출력은 계산만 되고 버려짐). 잔차 관측·적용 순서는 baseline.py(벤치마크)와 같다.
#   환경변수: WAM_RES_POLICY = 잔차 PPO zip(비우면 잔차 없음 = cascade 단독).
#            WAM_SAFE=1 안전 병합: 같은 계획의 그림자 B2D PID 가 제동할 때
#              정지 계획(desired<0.4 m/s) 또는 급감속(v/desired > WAM_SAFE_RATIO, 기본 1.25) → B2D 제동(1.0)·가속 0,
#              그 외 B2D 제동(1.1<v/desired≤비율) → 가속만 0(제동은 cascade). 조향은 항상 cascade.
#            WAM_SAFE_HOLD=초 강제 제동 뒤 이 시간 동안 제동 1.0 유지(기본 0, 계획의 정지 신호 깜빡임 대응). merge 기록: 1 가속 차단, 2 강제 제동, 3 유지, 4 출발 보조
#            WAM_LITE_PRE=1 학생 전처리 경량화(student_lite.py), WAM_LITE_IO=1 시각화·매 틱 json 끔(stage_timer.py)
#            WAM_STUDENT_HZ=10/4/2 학생을 2·5·10 틱마다만 추론(뱅크 번호 유지 → 추론 틱 출력은 20 Hz 와 비트 동일, 사이 틱은 직전 계획 당김),
#            WAM_STUDENT_GRAPH=1 학생 프레임 전체 CUDA Graph(student_graph.py, 출력 비트 동일)
#            WAM_RECORD=<폴더> 학생 입력·출력 틱별 기록(recorder.py, 오프라인 경량화 비교용)
#            WAM_SAFE_LAUNCH=1 v<1 m/s 에서 그림자 B2D 가속이 더 크면 그것을 사용(강제 제동으로 선 뒤 cascade 가 출발 못 하는 문제)
#   평가기 --agent 로 이 파일을 준다(run_cl.sh 셋째 인자). 틱별 기록: $SAVE_PATH/ctrl_<경로>.npz
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/workspace/sv/rl/pid_track")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch113_compat  # noqa: E402,F401
import controllers as C  # noqa: E402
import residual_env as RE  # noqa: E402
import stage_timer  # noqa: E402
from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent  # noqa: E402


def get_entry_point():
    return "WamCascadeAgent"


class _EnvShim:
    """residual_env.features 가 읽는 env 속성만(cur·pid·prev_steer)."""

    def __init__(self, ctrl):
        self.pid, self.cur, self.prev_steer = ctrl, None, 0.0


class WamCascadeAgent(LaQTeacherSparseAgent):

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self.ctrl = C.Cascade()
        self.env_shim = _EnvShim(self.ctrl)
        p = os.environ.get("WAM_RES_POLICY", "")
        self.pol = None
        if p:
            from stable_baselines3 import PPO
            self.pol = PPO.load(p, device="cpu")
        self.prev_act = np.zeros(2, np.float32)
        self.meta = None
        self.clog = []
        self.safe = os.environ.get("WAM_SAFE", "0") == "1"
        self.safe_ratio = float(os.environ.get("WAM_SAFE_RATIO", "1.25"))
        self.safe_hold = int(round(float(os.environ.get("WAM_SAFE_HOLD", "0")) / 0.05))   # 강제 제동 유지 틱(초 → 0.05 s 틱), 0 = 유지 없음
        self.hold_left = 0
        self.safe_launch = os.environ.get("WAM_SAFE_LAUNCH", "0") == "1"
        if os.environ.get("WAM_LITE_PRE", "0") == "1":          # 학생 전처리 경량화(JPEG 병렬 + GPU 전처리, 재학습 없음) — stage_timer 보다 먼저
            import student_lite
            student_lite.install(self)
        self.prof = stage_timer.install(self)
        if os.environ.get("WAM_STUDENT_HZ", "20") != "20" or os.environ.get("WAM_STUDENT_GRAPH", "0") == "1":
            import student_graph                                 # 학생 10 Hz 추론 / CUDA Graph(재학습 없음)
            student_graph.install(self)
        if os.environ.get("WAM_RECORD"):
            import recorder
            recorder.install(self)
        print(f"[WamCascade] 제어기 cascade, 잔차 {p or '없음'}, 안전 병합 {self.safe} (비율 {self.safe_ratio}, 유지 {self.safe_hold} 틱, 출발 보조 {self.safe_launch})", flush=True)

    def run_step(self, input_data, timestamp):
        self.prof["new_tick"]()
        self._stu_k = getattr(self, "_stu_k", -1) + 1             # run_step 호출 번호(student_graph.stu_skip 판단)
        tw = time.perf_counter(); gap_ms = 1000 * (tw - self._tw_prev) if getattr(self, "_tw_prev", None) else 0.0; self._tw_prev = tw
        control = super().run_step(input_data, timestamp)       # 학생 계획 + B2D PID(버림)
        base_ms = 1000 * (time.perf_counter() - tw)              # 학생 추론 (+ 0.5 s 마다 교사 호출) 벽시계 ms
        md = self.pid_metadata
        temp, spat = np.asarray(md["plan_temp"], float), np.asarray(md["plan_spat"], float)
        v = float(input_data["SPEED"][1]["speed"])
        t0 = time.perf_counter()
        e = self.env_shim
        e.cur = dict(temp=temp, spat=spat, v=v)
        if self.meta is None:                                    # 첫 틱: 관측용 meta 를 만들고 내부 상태는 되돌린다(ResidualEnv.reset 과 같음)
            self.ctrl.res = (0.0, 0.0)
            self.meta = self.ctrl(temp, spat, v)[3]
            self.ctrl.reset()
        act = np.zeros(2, np.float32)
        if self.pol is not None:
            act = np.clip(self.pol.predict(RE.features(e, self.prev_act, self.meta), deterministic=True)[0], -1, 1).astype(np.float32)
        self.ctrl.res = (float(act[0]) * RE.D_RES, float(act[1]) * RE.A_RES)
        st, th, br, self.meta = self.ctrl(temp, spat, v)
        e.prev_steer = st
        self.prev_act = act
        ms = 1000 * (time.perf_counter() - t0)
        self.clog.append((self.step, v, st, th, br, control.steer, control.throttle, control.brake, act[0], act[1], ms))
        merge = 0
        if self.safe and control.brake > 0:                      # 그림자 B2D PID 가 제동 중
            ds = float(md.get("desired_speed", 1e9))
            if ds < 0.4 or v / max(ds, 1e-3) > self.safe_ratio:
                th, br, merge = 0.0, max(float(br), float(control.brake)), 2
                self.hold_left = self.safe_hold
            else:
                th, merge = 0.0, 1
        elif self.safe and self.hold_left > 0 and v > 0.5:       # 계획의 정지 신호가 한두 틱만 켜졌다 꺼져도 강제 제동을 유지
            th, br, merge = 0.0, 1.0, 3
        elif self.safe_launch and v < 1.0 and control.throttle > float(th):   # 정지·저속 출발: cascade 가 출발 못 하면 B2D 가속 사용
            th, br, merge = float(control.throttle), 0.0, 4
        if merge != 2 and self.hold_left > 0: self.hold_left -= 1
        self.clog[-1] = self.clog[-1] + (merge, base_ms, gap_ms) + self.prof["row"]()
        control.steer, control.throttle, control.brake = float(np.clip(st, -1, 1)), float(np.clip(th, 0, 1)), float(np.clip(br, 0, 1))
        md.update(ctrl="cascade" + ("+res" if self.pol is not None else "") + ("+safe" if self.safe else ""), merge=merge, steer=control.steer, throttle=control.throttle,
                  brake=control.brake, res=[float(act[0]), float(act[1])], ctrl_ms=ms)
        self.prev_control = control
        return control

    def destroy(self):
        try:
            if self.clog:
                out = os.path.join(os.environ.get("SAVE_PATH", "."), f"ctrl_{os.path.basename(str(self.save_path))}_{int(time.time())}.npz")
                np.savez_compressed(out, log=np.array(self.clog, np.float32),
                                    cols=np.array("step v steer th br b2d_steer b2d_th b2d_br res_d res_a ms merge base_ms gap_ms".split() + ["t_" + k for k in stage_timer.STAGES]))
                print(f"[WamCascade] 틱 {len(self.clog)}, 제어 계산 평균 {np.mean([r[10] for r in self.clog]):.1f} ms → {out}", flush=True)
        finally:
            self.prof["flush"]()
            super().destroy()
