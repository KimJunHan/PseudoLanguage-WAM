# 신규(2026-12-02): 교사 토큰 계획 모드 재선택 머리 — B2D 폐쇄 루프 에이전트 사본(준비만, 미실행 — 실행은 개방 루프 판정 PASS 와 사용자 승인 뒤).
#   사전 등록 docs/b2d_teacher_rerank_20261202.md §7. 기반 = hipad_b2d_laq_teacher_agent.LaQTeacherSparseAgent(220 경로·Dev10 최종 에이전트, 무수정 상속).
#   바뀌는 것 하나: plan_decoder.select 의 모드 선택(anchor_refer spat_2m cls argmax)을 머리 선택 argmin(ŷ_L2 + μ·p̂_col) 으로 바꾼다.
#     방법 = select 에 들어가는 refer 묶음 cls 에서 머리가 고른 모드에만 +1e4 를 더한 뒤 원 select 를 그대로 부른다
#     (B2D 에서 refer cls 는 모드 argmax 에만 쓰이고 temp_2hz 재채점은 refer cls 를 바꾸지 않음 — plan_decoder.select 확인) →
#     같은 모드 번호가 temp·spat·speed 모든 묶음에 공유되고, rescore_speed(all_col 정지)·PID 는 원 코드 그대로 돈다.
#   머리 입력 = 학습과 같은 정의: X0 33 열(tools/nusc_action_head/b2d_online.x0_from 의 앞 33 열 = prep_b2d·prep_rerank_b2d 와 같은 식) 표준화(final 의 x0stats),
#     feat16 = 마지막 plan_refine 층 plan_cls_branch 입력 48 × 256, 교사 = 이번 틱 교사 출력(2 Hz 갱신·재사용)의 7 폴더 → common_b2d.teacher_tokens → 같은 PCA(pca.npz).
#   환경: RERANK_W(기본 results/b2d_teacher_rerank_20261202) · RERANK_ARM(G·S·O, 기본 G) · RERANK_SEED(기본 0)
#         RERANK_DRIVE=1 이면 선택 교체, 0 이면 그림자 모드(계산·기록만, 주행은 배포 선택) — 기본 1.
#   S 군(섞기)은 폐쇄 루프에서 정의되지 않는다(장면 순열은 오프라인 표본 단위) → 폐쇄 루프 교사 대조는 O(끔)만, 필요하면 '다른 경로 교사 캐시 재생'은 별도 승인.
import json
import os
import sys

import numpy as np
import torch

from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent

_R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
for _p in ("tools/nusc_action_head", "tools/b2d_teacher_rerank", "tools/nusc_teacher_rerank"):
    sys.path.insert(0, os.path.join(_R, _p))
os.environ.setdefault("ACTION_DS", "b2d")
os.environ.setdefault("RERANK_W", os.path.join(_R, "results/b2d_teacher_rerank_20261202"))
import b2d_online as BO  # noqa: E402  (x0_from 재사용 — 앞 33 열만 씀)
import common_b2d as CB  # noqa: E402
import head as NH  # noqa: E402  (nuScenes 통과본 머리 모듈 — 같은 build_model)
from build_teacher_tokens_b2d import project  # noqa: E402


def get_entry_point():
    return "LaQTeacherRerankAgent"


class _CurKeeper:
    """교사 주입 래퍼 바깥: 호출 전 이번 틱 교사 출력을 머리용으로 보관(안쪽 래퍼가 호출 전에 비움)."""

    def __init__(self, inner, agent):
        self._inner = inner; self._agent = agent

    def __call__(self, *args, **kwargs):
        self._agent._rr_cur = self._agent._teacher_cur
        if self._agent._rr_cur is None:
            raise RuntimeError("이번 틱 교사 출력 없음")
        return self._inner(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class LaQTeacherRerankAgent(LaQTeacherSparseAgent):

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)                          # self.model = _TeacherInjectingModel(모델)
        W = os.environ["RERANK_W"]
        self._rr_arm = os.environ.get("RERANK_ARM", "G"); seed = int(os.environ.get("RERANK_SEED", "0"))
        if self._rr_arm not in ("G", "O"):
            raise RuntimeError("폐쇄 루프 군은 G 또는 O(섞기 S 는 오프라인 정의)")
        self._rr_drive = os.environ.get("RERANK_DRIVE", "1") == "1"
        f = np.load(os.path.join(W, f"final_s{seed}_{self._rr_arm}.npz"))
        self._rr_mu = float(f["mu"])
        st = np.load(os.path.join(W, f"x0stats_s{seed}_{self._rr_arm}.npz")); self._x0_mu, self._x0_sd = st["mu"], st["sd"]
        p = np.load(os.path.join(W, "teacher", "pca.npz")); self._pca = {k: p[k].astype(np.float64) for k in p.files}
        m = NH.build_model(self._rr_arm, 33, CB.SEG)
        sd = torch.load(os.path.join(W, f"head_s{seed}_{self._rr_arm}.pth"), map_location="cpu", weights_only=True)
        m.load_state_dict(sd)
        import hashlib
        if hashlib.md5(open(os.path.join(W, f"head_s{seed}_{self._rr_arm}.pth"), "rb").read()).hexdigest() != str(f["head_md5"]):
            raise RuntimeError("머리 가중치 md5 ≠ final 기록")
        self._rr_head = m.to(self.device).eval()
        self._rr_log = []; self._rr_cur = None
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
            x0 = (BO.x0_from(rec)[..., :33] - ag._x0_mu) / ag._x0_sd
            q = cap["feat"][0].float()[None]
            t = None
            if ag._rr_arm == "G":
                cur = ag._rr_cur
                h, msk = CB.split_online(cur["qwen_hidden"][0].float().cpu().numpy(), cur["qwen_mask"][0].cpu().numpy(), cur["qwen_type"][0].cpu().numpy())
                t = torch.as_tensor(project(CB.teacher_tokens(h, msk), ag._pca).astype(np.float32), device=ag.device)[None]
            with torch.no_grad():
                l2h, pc = ag._rr_head(torch.as_tensor(x0, dtype=torch.float32, device=ag.device), q.to(ag.device), t)
            score = (l2h + ag._rr_mu * torch.sigmoid(pc))[0]
            k = int(torch.argmin(score)); dep = int(np.argmax(rec["cls"]))
            ag._rr_log.append(dict(step=int(ag.step), sel=k, dep=dep, pcol_sel=float(torch.sigmoid(pc[0, k])), pcol_dep=float(torch.sigmoid(pc[0, dep]))))
            if ag._rr_drive and k != dep:
                c = cls_preds[ref_g].clone(); c[0, 0, k] = c[0, 0, k] + 1e4          # 원 select 의 argmax 가 k 를 고르게(다른 처리 불변)
                cls_preds = list(cls_preds); cls_preds[ref_g] = c
            return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
        pd.select = select
        self.model = _CurKeeper(self.model, self)

    def destroy(self):
        try:
            p = os.path.join(str(getattr(self, "save_path", ".")), "rerank_head_log.json")
            json.dump(dict(arm=self._rr_arm, drive=self._rr_drive, mu=self._rr_mu, steps=self._rr_log), open(p, "w"))
        finally:
            super().destroy()
