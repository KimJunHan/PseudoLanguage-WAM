# 수정(2026-12-03): 새 파일 — L1-T 교사 의도 머리의 폐쇄 루프 구동기(docs/b2d_improve_prereg_20261203.md §3.3).
"""L1 에이전트(hipad_b2d_laq_teacher_l1_agent_20261203.LaQTeacherL1Agent)가 정지·막힘 조건을 만족한 틱에만 query() 를 부른다.
입력 정의는 학습(tools/b2d_improve/l1t_head_20261203.py)과 같다:
  X0 33 열 = tools/nusc_action_head/b2d_online.x0_from(rec)[..., :33] (refer cls, temp_2hz 48 모드, 박스 재채점 충돌 표시),
  feat = 마지막 plan_refine 층 plan_cls_branch 입력 (48, 256), 교사 = 이번 틱 교사 출력 → common_b2d.teacher_tokens → 같은 PCA.
기록은 plan_decoder.select 를 감싸 매 틱 남긴다(출력·선택 무변경: 원 select 를 같은 인자로 부른다).
반환 (p, sg): p = P(옆 이동) = P1 + P2, sg = 에이전트 후보 부호. 에이전트 법선 n = (−t_y, t_x) 이므로 +d 는 −x 쪽:
  라벨 1(o ≤ −1.5, −x 쪽) → sg = +1, 라벨 2(+x 쪽) → sg = −1. P1 ≥ P2 이면 라벨 1 쪽.
"""
import hashlib
import os
import sys

import numpy as np
import torch

_R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
for _p in ("tools/nusc_action_head", "tools/b2d_teacher_rerank", "tools/nusc_teacher_rerank", "tools/b2d_improve"):
    if os.path.join(_R, _p) not in sys.path:
        sys.path.insert(0, os.path.join(_R, _p))
os.environ.setdefault("ACTION_DS", "b2d")
os.environ.setdefault("RERANK_W", os.path.join(_R, "results/b2d_teacher_rerank_20261202"))
import common_b2d as CB  # noqa: E402
from build_teacher_tokens_b2d import project  # noqa: E402
import l1t_head_20261203 as LH  # noqa: E402


def x0_33(rec):
    """tools/nusc_action_head/b2d_online.x0_from 의 앞 33 열과 같은 식(head_v2 import 없이 — 'common' 모듈 이름 충돌 회피).
    시험 test_l1t_online_20261203.py 가 prep_s0_val X0 와 비트 동일을 확인한다."""
    cls = rec["cls"][None]; reg = rec["reg2"][None]; n, M = cls.shape
    r12 = reg.reshape(n, M, 12)
    rank = np.argsort(np.argsort(-cls, 1), 1).astype(np.float32); top = reg[np.arange(n), cls.argmax(1)]
    x = np.concatenate([r12, r12 - r12.mean(1, keepdims=True), cls[..., None], rank[..., None],
                        np.linalg.norm(reg - top[:, None], axis=-1), rec["coll_box"].astype(np.float32)[None, :, None]], -1)
    return x.astype(np.float32)


class _CurKeeper:
    """교사 주입 래퍼가 호출 중 _teacher_cur 를 비우기 전에 머리용으로 보관."""

    def __init__(self, inner, gate):
        self._inner = inner; self._gate = gate

    def __call__(self, *a, **k):
        self._gate._cur = self._gate._agent._teacher_cur
        return self._inner(*a, **k)

    def __getattr__(self, n):
        return getattr(self._inner, n)


class L1TGate:
    def __init__(self, d, arm, seed, agent):
        if arm not in ("G", "O"):
            raise RuntimeError("폐쇄 루프 L1-T 군은 G 또는 O")
        self._agent = agent; self.arm = arm; self.dev = agent.device
        pth = os.path.join(d, f"head_s{seed}_{arm}.pth")
        v = np.load(os.path.join(d, f"val_s{seed}_{arm}.npz"))
        if hashlib.md5(open(pth, "rb").read()).hexdigest() != str(v["md5"]):
            raise RuntimeError("L1-T 머리 md5 ≠ 학습 기록")
        st = np.load(os.path.join(d, f"stats_s{seed}_{arm}.npz")); self._mu, self._sd = st["mu"], st["sd"]
        m = LH.build(arm, 33, CB.SEG)
        m.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        self._m = m.to(self.dev).eval()
        p = np.load(os.path.join(os.environ["RERANK_W"], "teacher", "pca.npz")); self._pca = {k: p[k].astype(np.float64) for k in p.files}
        self._cur = None; self._rec = None; self._feat = None
        # 모델 찾기: agent.model = _OutKeeper(_TeacherInjectingModel(모델))
        inner = agent.model
        while not hasattr(inner, "named_modules"):
            inner = inner._inner if hasattr(inner, "_inner") else inner._model
        for name, mod in inner.named_modules():
            if name.startswith("head.onedecoder_head.plan_refine.") and name.endswith(".plan_cls_branch"):
                mod.register_forward_hook(lambda mm, i, o: setattr(self, "_feat", i[0].detach()))
        pd = inner.head.onedecoder_head.plan_decoder
        at = [tuple(t) for t in pd.anchor_types]
        ref_g = at.index(tuple(pd.anchor_refer)); t2 = at.index(("temp", "2hz"))
        orig = pd.select
        gate = self

        def select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
            rec = dict(cls=cls_preds[ref_g][0, 0].detach().float().cpu().numpy().copy(),
                       reg2=reg_preds[t2][0, 0].detach().float().cpu().numpy().copy())
            cb = np.zeros(len(rec["cls"]), bool)
            if pd.with_rescore and len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0:
                c0 = cls_preds[t2][:, 0].detach().clone(); r0 = reg_preds[t2][:, 0].detach().clone()
                mc = motion_output["classification"][-1].sigmoid(); mr = motion_output["prediction"][-1].cumsum(-2)
                conf = det_output["classification"][-1].sigmoid().max(dim=-1).values
                c1, _ = pd.rescore(c0.clone(), r0, mc, mr, det_output["prediction"][-1], conf, ego_fut_mode=r0.shape[1])
                cb = (c1 != c0)[0].cpu().numpy()
            rec["coll_box"] = cb
            gate._rec = rec
            return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
        pd.select = select
        agent.model = _CurKeeper(agent.model, self)

    @torch.no_grad()
    def query(self):
        if self._rec is None or self._feat is None:
            raise RuntimeError("L1-T: 이번 틱 계획 기록 없음")
        x0 = (x0_33(self._rec) - self._mu) / self._sd
        t = None
        if self.arm == "G":
            cur = self._cur
            if cur is None:
                raise RuntimeError("L1-T: 이번 틱 교사 출력 없음")
            h, msk = CB.split_online(cur["qwen_hidden"][0].float().cpu().numpy(), cur["qwen_mask"][0].cpu().numpy(), cur["qwen_type"][0].cpu().numpy())
            t = torch.as_tensor(project(CB.teacher_tokens(h, msk), self._pca).astype(np.float32), device=self.dev)[None]
        P = torch.softmax(self._m(torch.as_tensor(x0, dtype=torch.float32, device=self.dev), self._feat[0].float()[None].to(self.dev), t), -1)[0]
        P = P.cpu().numpy()
        return float(P[1] + P[2]), (1.0 if P[1] >= P[2] else -1.0)
