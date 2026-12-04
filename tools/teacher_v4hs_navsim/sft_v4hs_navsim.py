# 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM 판 — 새 파일. nuScenes tools/teacher_v4hs/sft_v4hs.py(무수정 import)와 같은 공동 손실을
#   NAVSIM v4H 데이터셋(tools/teacher_v4h_navsim/sft_v4h_navsim.py, 무수정 import)에 붙인다.
"""- V4HSNavDataset: V4HNavDataset 표본 + 토큰 센서 정답(data/vla_teacher/v4hs_navsim/tok_navtrain_*.npy, 행 = targets_navtrain.json tokens 순서)
  + 물체 센서 정답(obj_navtrain.pkl). 정답 생성 = tools/teacher_v4h_navsim/sensor_targets_v4hs_navsim.py + da_depth/da_fill_v4hs_navsim.py.
- joint_loss_hs_nav: sft_v4hs.joint_loss_hs 와 같은 식(CE + λ·머리 + λ_s·L_s, λ = 0.1, λ_s = sft_v4hs.LAMBDA_S = 0.1),
  현재 프레임 특징만 NAVSIM 3 캠(1,536 토큰) 판(head_v4h_navsim.current_frame_feats).
- 머리 손실·센서 손실 함수 = tools/teacher_v4hs/head_v4hs.py 그대로(set_loss_hs·token_terms·sensor_total). NAVSIM 은 레이더가 없어
  vr 정답이 전부 NaN → vr_tok·vr_obj 항은 유효 정답 0 개(값 0, 기울기 0)가 된다(사전 등록 docs/teacher_v4hs_navsim_prereg_20261204.md §1)."""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs", "tools/teacher_v4h_navsim"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4h_navsim as SHN  # noqa: E402
import head_v4h_navsim as HN  # noqa: E402
import head_v4h as H  # noqa: E402
import head_v4hs as HS  # noqa: E402
import sft_v4hs as SS4  # noqa: E402  (LAMBDA_S·collate 를 nuScenes 와 같은 값·함수로 쓰기 위해 import 만)

LAYER = SHN.LAYER          # 18
LAMBDA = SHN.LAMBDA        # 0.1
LAMBDA_S = SS4.LAMBDA_S    # 0.1
TGT_DIR = os.environ.get("V4HS_NAV_TGT_DIR", os.path.join(ROOT, "data/vla_teacher/v4hs_navsim"))
TGT_SFX = os.environ.get("V4HS_NAV_TGT_SFX", "")
_T = {}


def targets():
    if "row" not in _T:
        meta = json.load(open(os.path.join(TGT_DIR, f"targets_navtrain{TGT_SFX}.json")))
        if "DA" not in str(meta.get("da", "")) and "src 2 채움" not in str(meta.get("da", "")):
            raise SystemExit(f"{TGT_DIR}: DA 칸이 채워지지 않은 정답(da={meta.get('da')})")
        _T["row"] = {t: i for i, t in enumerate(meta["tokens"])}
        # 프로젝트 자체 생성 파일(sensor_targets_v4hs_navsim.py 산출, 신뢰 경로) — pickle 사용은 그 이유로 허용
        _T["obj"] = pickle.load(open(os.path.join(TGT_DIR, f"obj_navtrain{TGT_SFX}.pkl"), "rb"))
    if "mm" not in _T or _T.get("pid") != os.getpid():      # 작업자마다 memmap 을 새로 연다
        _T["mm"] = {k: np.load(os.path.join(TGT_DIR, f"tok_navtrain_{k}{TGT_SFX}.npy"), mmap_mode="r") for k in ("hist", "dmin", "dmed", "src", "vr")}
        _T["pid"] = os.getpid()
    return _T


class V4HSNavDataset(SHN.V4HNavDataset):
    def __getitem__(self, i):
        import torch
        item = super().__getitem__(i)
        tok = self.recs[i]["token"]
        t = targets()
        if tok not in t["row"]:
            raise KeyError(f"{tok}: 센서 정답 없음")
        r = t["row"][tok]; mm = t["mm"]
        item["tok_tgt"] = {k: torch.from_numpy(np.array(mm[k][r])) for k in mm}
        if item["tok_tgt"]["src"].shape[0] != HN.N_TOK:
            raise ValueError(f"{tok}: 토큰 정답 {item['tok_tgt']['src'].shape[0]} != {HN.N_TOK}")
        o = t["obj"][tok]
        if len(o["vr_radar"]) != len(item["head_gt"]["cls"]):
            raise ValueError(f"{tok}: 물체 센서 정답 {len(o['vr_radar'])} != 머리 GT {len(item['head_gt']['cls'])}")
        item["obj_tgt"] = {k: o[k] for k in ("r_L_near", "vr_radar")}
        return item


collate_v4hs = SS4.collate_v4hs


def joint_loss_hs_nav(model, head, tokhead, batch, rope="mrope", lam=LAMBDA, lam_s=None):
    """sft_v4hs.joint_loss_hs 와 같은 식 — 현재 프레임 특징 추출만 3 캠 판."""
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
    feats = HN.current_frame_feats(out.hidden_states[LAYER], batch["input_ids"], img_id)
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
