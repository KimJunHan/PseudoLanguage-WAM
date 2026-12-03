# 수정(2026-12-03): 교사 v4H — 새 파일. v4 SFT(텍스트 CE) + 3D 회귀 머리 집합 손실의 공동 학습 부품. v4 코드(sft_v4.py)는 import 만(무수정).
"""- V4HDataset: v4 표본 + 머리 정답(head_gt_{split}.pkl, token 으로) + 현재 프레임 6 캠 광선(3072, 6).
- collate_v4h: sft_common.collate + head_gt 목록 + rays 텐서.
- joint_loss: lm_forward(output_hidden_states) 한 번 → (i) 정답 위치 CE(sft_common.sft_loss 와 같은 식), (ii) hidden_states[18]
  (= 18 층 출력, 학생 캐시 context 와 같은 층)의 현재 프레임 영상 토큰 → RegHead3D → 집합 손실. 총 = CE + λ·머리 손실(λ 사전 등록 0.1)."""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4")); sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import head_v4h as H  # noqa: E402

LAYER = 18
LAMBDA = 0.1
GT_DIR = os.path.join(ROOT, "data/vla_teacher/v4h")
_GT = {}


def head_gt(split="train"):
    if split not in _GT:
        # 프로젝트 자체 생성 파일(build_head_gt_v4h.py 산출, 신뢰 경로) — pickle 사용은 그 이유로 허용
        _GT[split] = pickle.load(open(os.path.join(GT_DIR, f"head_gt_{split}.pkl"), "rb"))
    return _GT[split]


def rays_for(rec, g):
    names = [os.path.basename(os.path.dirname(p)) for p in rec["cams"]]
    if names != H.CAM_ORDER:
        raise ValueError(f"{rec['token']}: 현재 프레임 카메라 순서 {names} != {H.CAM_ORDER}")
    return H.cam_rays(g["calib"])


class V4HDataset(SV.V4Dataset):
    split = "train"

    def __getitem__(self, i):
        import torch
        item = super().__getitem__(i)
        rec = self.recs[i]
        g = head_gt(self.split)[rec["token"]]
        if len(g["cls"]) > 300:
            raise ValueError(f"{rec['token']}: GT {len(g['cls'])} > 쿼리 300")
        item["head_gt"] = {k: v for k, v in g.items() if k not in ("calib", "scene")}
        item["rays"] = torch.from_numpy(rays_for(rec, g))
        return item


def collate_v4h(items, pad_id):
    import torch
    out = S.collate(items, pad_id)
    if "head_gt" in items[0]:
        out["head_gt"] = [x["head_gt"] for x in items]
        out["rays"] = torch.stack([x["rays"] for x in items], 0)
    return out


def joint_loss(model, head, batch, rope="mrope", lam=LAMBDA):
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
