# 수정(2026-12-03): 센서 감독 교사 v4HS — 새 파일. v4H 공동 학습(sft_v4h, 무수정 import) + 센서 감독 손실.
"""- V4HSDataset: v4H 표본 + 토큰 센서 정답(tok_train_*.npy, 행 = targets_train.json tokens 순서) + 물체 센서 정답(obj_train.pkl).
- joint_loss_hs: lm_forward 한 번 → CE + λ·머리(v4H 와 같은 값) + λ_s·센서(토큰 머리 + 물체 항). λ = 0.1(v4H), λ_s = LAMBDA_S(사전 등록)."""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4", "tools/teacher_v4h"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4h as SH  # noqa: E402
import head_v4h as H  # noqa: E402
import head_v4hs as HS  # noqa: E402

LAYER = SH.LAYER
LAMBDA = SH.LAMBDA
LAMBDA_S = 0.1   # 사전 고정(근거 docs/teacher_v4hs_prereg_20261203.md §1.1: 초기 크기 맞춤, λ = 0.1 선택과 같은 규칙)
TGT_DIR = os.environ.get("V4HS_TGT_DIR", os.path.join(ROOT, "data/vla_teacher/v4hs"))
TGT_SFX = os.environ.get("V4HS_TGT_SFX", "")
_T = {}


def targets():
    if "row" not in _T:
        meta = json.load(open(os.path.join(TGT_DIR, f"targets_train{TGT_SFX}.json")))
        _T["row"] = {t: i for i, t in enumerate(meta["tokens"])}
        # 프로젝트 자체 생성 파일(sensor_targets_v4hs.py 산출, 신뢰 경로) — pickle 사용은 그 이유로 허용
        _T["obj"] = pickle.load(open(os.path.join(TGT_DIR, f"obj_train{TGT_SFX}.pkl"), "rb"))
    if "mm" not in _T or _T.get("pid") != os.getpid():      # 작업자마다 memmap 을 새로 연다
        _T["mm"] = {k: np.load(os.path.join(TGT_DIR, f"tok_train_{k}{TGT_SFX}.npy"), mmap_mode="r") for k in ("hist", "dmin", "dmed", "src", "vr")}
        _T["pid"] = os.getpid()
    return _T


class V4HSDataset(SH.V4HDataset):
    def __getitem__(self, i):
        import torch
        item = super().__getitem__(i)
        tok = self.recs[i]["token"]
        t = targets()
        if self.split != "train" or tok not in t["row"]:
            raise KeyError(f"{tok}: 센서 정답 없음(split {self.split})")
        r = t["row"][tok]; mm = t["mm"]
        item["tok_tgt"] = {k: torch.from_numpy(np.array(mm[k][r])) for k in mm}
        o = t["obj"][tok]
        if len(o["vr_radar"]) != len(item["head_gt"]["cls"]):
            raise ValueError(f"{tok}: 물체 센서 정답 {len(o['vr_radar'])} != 머리 GT {len(item['head_gt']['cls'])}")
        item["obj_tgt"] = {k: o[k] for k in ("r_L_near", "vr_radar")}
        return item


def collate_v4hs(items, pad_id):
    import torch
    out = SH.collate_v4h(items, pad_id)
    if "tok_tgt" in items[0]:
        out["tok_tgt"] = {k: torch.stack([x["tok_tgt"][k] for x in items], 0) for k in items[0]["tok_tgt"]}
        out["obj_tgt"] = [x["obj_tgt"] for x in items]
    return out


def joint_loss_hs(model, head, tokhead, batch, rope="mrope", lam=LAMBDA, lam_s=None):
    import torch
    import torch.nn.functional as F
    lam_s = LAMBDA_S if lam_s is None else lam_s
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
    objs = [{k: torch.as_tensor(v, device=feats.device, dtype=torch.float32) for k, v in o.items()} for o in batch["obj_tgt"]]
    loss_head, parts, sens_obj = HS.set_loss_hs(outs, gts, objs)
    to = tokhead(feats, batch["rays"])
    tt = {k: v.to(feats.device) for k, v in batch["tok_tgt"].items()}
    sens_tok = HS.token_terms(to, tt)
    loss_s, sp = HS.sensor_total(sens_tok, sens_obj)
    st = dict(ce=ce.mean().item() if n else 0.0, acc=(logits.argmax(-1) == tgt).float().mean().item() if n else 0.0, n=n,
              head=float(loss_head.detach()), sens=float(loss_s.detach()), **{f"h_{k}": v for k, v in parts.items()},
              **{f"hs_{k}": v for k, v in sp.items()})
    return loss_txt + lam * loss_head + lam_s * loss_s, n, st
