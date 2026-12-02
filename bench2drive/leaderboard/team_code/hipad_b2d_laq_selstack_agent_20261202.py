# 신규(2026-12-02): 데이터셋 공통 선택 스택(docs/selstack_unify_20261202.md) — B2D 폐쇄 루프 에이전트 사본. **준비만, 미실행**
#   (실행 = 새 통일 GRPO 체크포인트에서 B2D 구성 요소 학습·개방 루프 판정 뒤 + 사용자 승인; CARLA 기동은 승인 사항).
#   기반 = hipad_b2d_laq_teacher_agent.LaQTeacherSparseAgent(무수정 상속). 바뀌는 것: plan_decoder.select 의 모드 선택(refer 묶음 cls argmax)을
#   tools/selstack/runtime.SelStackRuntime 의 선택(① 안전 필터 → ② EC → ③④ 판정기)으로 바꾼다. 방법은 교사 재선택 에이전트 사본과 같다:
#   고른 모드의 refer cls 에 +1e4 → 원 select 가 그 모드를 고름(같은 모드 번호가 temp·spat·speed 묶음 공유, rescore_speed·PID 원 코드 그대로).
#   한 틱 자료(row) = 오프라인 B2D 어댑터와 같은 정의: temp_2hz 48 모드(6 × 0.5 s) → x 전진 좌표(라이다 y 전진을 −90° 회전), 방위 = traj_yaw 규칙,
#     feat = 마지막 plan_refine plan_cls_branch 입력, raw = resc = refer cls(상류 = 배포 선택), veto 없음, ego = [x, −y, −compass + π/2, speed, 0, |acc|, 0],
#     af = geom.ag_block(모델 검출 앵커 ≥ 0.15·운동 예측, 같은 회전).
#   환경: SELSTACK_DIR(구성 요소 폴더, 필수), SELSTACK_DRIVE=1(교체) / 0(그림자: 계산·기록만).
import json
import os
import sys

import numpy as np

from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent

_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _R)
from tools.selstack import geom as G  # noqa: E402
from tools.selstack.runtime import SelStackRuntime  # noqa: E402
from tools.selstack.adapters.nusc import traj_yaw, ROT  # noqa: E402  (같은 회전·방위 규칙 — 데이터셋 무관 함수)

B2D_RECT = (0.5 - 4.89 / 2, 0.5 + 4.89 / 2, 1.84 / 2)   # plan_decoder B2D ego_size[0:2]·rescore_ego_offset 0.5


def get_entry_point():
    return "LaQSelStackAgent"


class LaQSelStackAgent(LaQTeacherSparseAgent):

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self._ss = SelStackRuntime(os.environ["SELSTACK_DIR"])
        self._ss_drive = os.environ.get("SELSTACK_DRIVE", "1") == "1"
        self._ss_log = []; self._ss_ego = None
        inner = self.model._model
        pd = inner.head.onedecoder_head.plan_decoder
        at = [tuple(t) for t in pd.anchor_types]
        ref_g = at.index(tuple(pd.anchor_refer)); t2 = at.index(("temp", "2hz"))
        cap = {}
        for name, mod in inner.named_modules():
            if name.startswith("head.onedecoder_head.plan_refine.") and name.endswith(".plan_cls_branch"):
                mod.register_forward_hook(lambda mm, i, o: cap.__setitem__("feat", i[0].detach()))
        orig = pd.select
        ag = self
        cfg = self._ss.cfg

        def select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
            cls = cls_preds[ref_g][0, 0].detach().float().cpu().numpy().astype(np.float64)
            reg = ROT(reg_preds[t2][0, 0].detach().float().cpu().numpy().astype(np.float64))      # (48,6,2)
            poses = np.concatenate([reg, traj_yaw(reg)[..., None]], -1)
            dc = det_output["classification"][-1][0].sigmoid().float(); conf, lab = dc.max(-1)
            keep = (conf >= 0.15).nonzero()[:, 0]
            an = det_output["prediction"][-1][0][keep].detach().double().cpu().numpy()
            mc = motion_output["classification"][-1][0][keep].sigmoid().detach().double().cpu().numpy()
            mr = motion_output["prediction"][-1][0][keep].cumsum(-2).detach().double().cpu().numpy()[:, :, :6]
            A = max(len(an), 1)
            pad = lambda x, v: np.concatenate([x, np.full((A - len(x),) + x.shape[1:], v)], 0) if len(x) < A else x
            dims = np.exp(np.minimum(an[:, [3, 4]], 5.0)) if len(an) else np.zeros((0, 2))
            af = G.ag_block(poses[None], pad(conf[keep].double().cpu().numpy(), 0.0)[None], pad(ROT(an[:, :2]), 0.0)[None],
                            pad(np.arctan2(an[:, 6], an[:, 7]) - np.pi / 2, 0.0)[None], pad(ROT(an[:, 8:10]), 0.0)[None],
                            pad(np.maximum(dims[:, 0], 0.1), 0.1)[None], pad(np.maximum(dims[:, 1], 0.1), 0.1)[None],
                            pad((dims[:, 0] < 2.0) & (dims[:, 1] < 1.0), False)[None],
                            pad(ROT(mr + an[:, None, None, :2]), 0.0)[None], pad(mc, 1.0 / 6)[None], B2D_RECT, dt=0.5)[0]
            K = len(cls)
            row = dict(poses=poses, traj=((reg - np.array(cfg["traj_off"])) / np.array(cfg["traj_scale"])).reshape(K, -1).astype(np.float32),
                       feat=cap["feat"][0].float().cpu().numpy(), raw=cls, resc=cls, sel=int(np.argmax(cls)), veto=np.zeros(K, bool),
                       L=np.linalg.norm(reg[:, -1], axis=-1), cmd=0, ego=np.asarray(ag._ss_ego, np.float64), af=af)
            k, info = ag._ss.step(row, ag.step / ag.frame_rate)
            dep = row["sel"]
            ag._ss_log.append(dict(step=int(ag.step), sel=int(k), dep=int(dep), **info))
            if ag._ss_drive and k != dep:
                c = cls_preds[ref_g].clone(); c[0, 0, k] = c[0, 0, k] + 1e4
                cls_preds = list(cls_preds); cls_preds[ref_g] = c
            return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
        pd.select = select

    def tick(self, input_data):
        td = super().tick(input_data)
        th = -(td["compass"] if not np.isnan(td["compass"]) else 0.0) + np.pi / 2
        acc = np.asarray(td.get("acceleration", np.zeros(3)), np.float64)
        self._ss_ego = [td["pos"][0], -td["pos"][1], th, float(td["speed"]), 0.0, float(np.hypot(acc[0], acc[1])), 0.0]
        return td

    def destroy(self):
        try:
            p = os.path.join(str(getattr(self, "save_path", ".")), "selstack_log.json")
            json.dump(dict(drive=self._ss_drive, cfg=self._ss.cfg, steps=self._ss_log), open(p, "w"))
        finally:
            super().destroy()
