# 수정(2026-12-03): 교사 v4H NAVSIM 판 — 새 파일. nuScenes sft_v4h.py(무수정)와 같은 공동 손실(CE + 0.1 × 머리 집합 손실, 18 층),
#   데이터셋만 NAVSIM(전방 3 캠 × [t−1.0 s, t], 448×896 bicubic) + 머리 정답 head_gt_navtrain.pkl.
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4", "tools/teacher_v4h"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import head_v4h_navsim as H  # noqa: E402
import sft_v4h as SH4  # noqa: E402  (LAYER·LAMBDA 를 nuScenes 와 같은 값으로 쓰기 위해 import 만)

LAYER = SH4.LAYER          # 18
LAMBDA = SH4.LAMBDA        # 0.1
RegHead3D = H.RegHead3D
CAM_N = 3
GT_PATH = os.path.join(ROOT, "data/vla_teacher/v4h_navsim/head_gt_navtrain.pkl")
_GT = {}


def head_gt():
    if "g" not in _GT:
        # 프로젝트 자체 생성 파일(build_head_gt_v4h_navsim.py 산출, 신뢰 경로) — pickle 사용은 그 이유로 허용
        _GT["g"] = pickle.load(open(GT_PATH, "rb"))
    return _GT["g"]


class V4HNavDataset(S.TeacherSFTDataset):
    def prompt(self, rec, drop_cmd=False, drop_ego=False):
        user = S.build_user_text(rec, drop_cmd, drop_ego)
        msgs = S.build_messages(S.system_text(rec, self.system_mode), user, CAM_N * (len(rec["cams_past"]) + 1))
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def __getitem__(self, i):
        import torch
        if self.n_cams != CAM_N:
            raise ValueError(f"NAVSIM v4H 는 {CAM_N} 캠(n_cams={self.n_cams})")
        old = S.load_images
        S.load_images = SV.load_images_v4          # 448×896 직접 bicubic(nuScenes v4 와 같은 함수, n_cams=3 으로 호출됨)
        try:
            item = super().__getitem__(i)
        finally:
            S.load_images = old
        rec = self.recs[i]
        names = [p.split("/")[-2] for p in rec["cams"]]
        if names != H.CAM_ORDER:
            raise ValueError(f"{rec['token']}: 현재 프레임 카메라 순서 {names} != {H.CAM_ORDER}")
        g = head_gt()[rec["token"]]
        if len(g["cls"]) > 300:
            raise ValueError(f"{rec['token']}: GT {len(g['cls'])} > 쿼리 300")
        item["head_gt"] = {k: v for k, v in g.items() if k in ("cls", "box", "vel", "r_c", "r_near", "disp", "disp_m")}
        item["rays"] = torch.from_numpy(H.cam_rays(g["calib"]))
        return item


collate_v4h = SH4.collate_v4h


def joint_loss(model, head, batch, rope="mrope", lam=LAMBDA):
    """sft_v4h.joint_loss 와 같은 식 — 현재 프레임 특징 추출만 3 캠 판."""
    import torch.nn.functional as F
    out = S.lm_forward(model, batch, rope, output_hidden_states=True)
    h = out.last_hidden_state
    lab = batch["labels"][:, 1:]; w = batch["weights"][:, 1:]
    m = lab != -100
    logits = S.base_of(model).lm_head(h[:, :-1][m]).float()
    tgt = lab[m]
    ce = F.cross_entropy(logits, tgt, reduction="none")
    n = int(m.sum())
    loss_txt = (ce * w[m].to(ce.dtype)).sum() / max(n, 1)
    img_id = S.base_of(model).config.image_token_id
    feats = H.current_frame_feats(out.hidden_states[LAYER], batch["input_ids"], img_id)
    outs = head(feats, batch["rays"])
    gts = [H.gt_to_device(g, feats.device) for g in batch["head_gt"]]
    loss_head, parts = H.set_loss(outs, gts)
    st = dict(ce=ce.mean().item() if n else 0.0, acc=(logits.argmax(-1) == tgt).float().mean().item() if n else 0.0, n=n,
              head=float(loss_head.detach()), **{f"h_{k}": v for k, v in parts.items()})
    return loss_txt + lam * loss_head, n, st
