# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — B2D 폐쇄 루프 에이전트 사본(준비만, 미실행 — 실행은 개방 루프 판정 뒤 사용자 승인).
#   기반 = hipad_b2d_laq_teacher_agent.LaQTeacherSparseAgent(220 경로·Dev10 최종 에이전트, 무수정 상속). 사전 등록 docs/b2d_action_head_20261202.md §6,
#   계획 docs/b2d_action_head_closedloop_plan_20261202.md.
#   바뀌는 것 하나: 모델 출력의 PID 입력 두 궤적(plan_speed_5hz → pred_temp_traj, plan_spat_2m → pred_spat_traj)을
#   행동 머리 v2 복호 궤적(교사 어휘 토큰 + 조각별 보정 ρ, forward_stop 복호, 0.5 s × 6)에서 다시 표본화한 궤적으로 바꾼다
#   (5 Hz 시간 보간 0.2..1.2 s / 원점 거리 2 m 간격 6 점 — tools/nusc_action_head/b2d_online.py). 원 계획 궤적은 *_plan 키로 남겨 기록한다.
#   행동 머리 입력 = 학습(prep_b2d)과 같은 정의: 마지막 plan_refine 층 plan_cls_branch 입력 48 × 256, X0 36 열(표준화 = train ev 통계),
#   교사 = 이번 틱 교사 출력(2 Hz 갱신·재사용)의 action 폴더 8 토큰 → 학습과 같은 PCA-256(teacher_act.npz 의 pca_mean·pca_W).
#   환경: ACTION_HEAD_W(기본 results/b2d_action_head_20261202) · ACTION_HEAD_ARM(기본 G) · ACTION_HEAD_SEED(기본 0)
#         ACTION_DRIVE=1 이면 PID 입력 대체, 0 이면 그림자 모드(계산·기록만, 주행은 원 계획) — 기본 1.
import json
import os
import sys

import numpy as np
import torch

from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent

_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(_R, "tools", "nusc_action_head"))
os.environ.setdefault("ACTION_DS", "b2d")
import b2d_online as BO  # noqa: E402
import common as AC  # noqa: E402
import v2 as AV2  # noqa: E402


def get_entry_point():
    return "LaQTeacherActionAgent"


class _ActionOutputModel:
    """(교사 주입 래퍼를 감싼다) 모델 호출 → 행동 머리 → 출력 dict 의 PID 입력 궤적 교체."""

    def __init__(self, inner, agent):
        self._inner = inner
        self._agent = agent

    def __call__(self, *args, **kwargs):
        ag = self._agent
        cur = ag._teacher_cur                                     # 안쪽 래퍼가 호출 뒤 비우므로 먼저 읽는다
        if cur is None:
            raise RuntimeError("이번 틱 교사 출력 없음")
        outputs = self._inner(*args, **kwargs)
        rec = ag._act_rec
        if "feat" not in rec:
            raise RuntimeError("행동 머리 입력 기록 없음(select/hook 미호출)")
        x0 = (BO.x0_from(rec) - ag._x0_mu) / ag._x0_sd
        q = rec["feat"][None]
        t = None
        if ag._act_arm != "O":
            t = torch.as_tensor(BO.teacher_action(cur["qwen_hidden"], cur["qwen_type"], ag._pca_mean, ag._pca_W), device=ag.device)
        with torch.no_grad():
            lo, rh = ag._act_head(torch.as_tensor(x0, device=ag.device), torch.as_tensor(q, device=ag.device), t)
        tok = lo.argmax(-1).cpu().numpy(); rho = rh.float().cpu().numpy()
        traj = AV2.decode_v2(ag._book, tok, rho)[0]               # (6, 2) 0.5 s 간격, 라이다 +x 오른쪽 +y 전방(계획 출력과 같은 좌표)
        bb = outputs[0]["img_bbox"]
        bb["plan_speed_5hz_plan"] = bb["plan_speed_5hz"]; bb["plan_spat_2m_plan"] = bb["plan_spat_2m"]
        bb["action_traj_2hz"] = torch.as_tensor(traj, dtype=torch.float32)
        if ag._act_drive:
            bb["plan_speed_5hz"] = torch.as_tensor(BO.resample_5hz(traj))
            bb["plan_spat_2m"] = torch.as_tensor(BO.resample_spat2m(traj))
        ag._act_log.append(dict(step=int(ag.step), tok=tok[0].tolist(), traj=np.round(traj, 3).tolist(),
                                plan_temp_2hz=np.round(np.asarray(bb["plan_temp_2hz"]), 3).tolist()))
        return outputs

    def __getattr__(self, name):
        return getattr(self._inner, name)


class LaQTeacherActionAgent(LaQTeacherSparseAgent):

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)                          # self.model = _TeacherInjectingModel(모델)
        W = os.environ.get("ACTION_HEAD_W", os.path.join(_R, "results/b2d_action_head_20261202"))
        self._act_arm = os.environ.get("ACTION_HEAD_ARM", "G"); seed = int(os.environ.get("ACTION_HEAD_SEED", "0"))
        self._act_drive = os.environ.get("ACTION_DRIVE", "1") == "1"
        spec = AC.SPECS["b2d"]
        self._book = AC.Codebook(spec["codebook"], spec["K"]).book
        z = np.load(os.path.join(W, "act_s0_train.npz"))
        ev = z["ev"]; f = z["X0"][ev].reshape(-1, z["X0"].shape[-1])
        self._x0_mu, self._x0_sd = f.mean(0), f.std(0) + 1e-6     # common.Data 와 같은 표준화(train ev 통계 — final 학습과 같음)
        ta = np.load(os.path.join(W, "teacher_act.npz"))
        self._pca_mean, self._pca_W = ta["pca_mean"].astype(np.float64), ta["pca_W"].astype(np.float64)
        m = AV2.build_model_v2(self._act_arm, z["X0"].shape[-1], spec["K"], spec["T"], spec["n_teacher"])
        m.load_state_dict(torch.load(os.path.join(W, f"head_s{seed}_{self._act_arm}.pth"), map_location="cpu", weights_only=True))
        self._act_head = m.to(self.device).eval()
        self._act_rec = BO.attach(self.model._model)              # 안쪽 실제 모델에 hook·select 감싸기
        self._act_log = []
        self.model = _ActionOutputModel(self.model, self)

    def destroy(self):
        try:
            p = os.path.join(str(getattr(self, "save_path", ".")), "action_head_log.json")
            json.dump(dict(arm=self._act_arm, drive=self._act_drive, steps=self._act_log), open(p, "w"))
        finally:
            super().destroy()
