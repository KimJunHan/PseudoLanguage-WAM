# 수정(2026-12-03): 사용자 결정 "C2 갈래에 장거리 정지 물체 추가" — 새 파일(부모 디코더 무수정, 상속).
#   C2-LS: 교사 Gaussian 장(현재 장면의 **정지 물체** 8 칸 중 정지 + **지도 배치 선** 12 칸, 불투명도 = 교사 신뢰도 보정값)을 검출·지도 질의의 위치 사전으로 쓴다.
#   교사 경로: Qwen2-VL-2B 교사 답(물체 위치·크기·방위·이동/정지, 지도 0/10/20 m 단면 횡거리) → 보정 Gaussian(tools/nusc_ggs_rerank/ggs_field.teacher_field, 무수정 import).
#   주입: det/map 앵커 인코더의 출력(질의 위치 임베딩, 매 refine 뒤 다시 계산됨)에 MLP(교사 장 특징 at 앵커) 를 더한다. MLP 마지막 층 0 초기화 → 시작 모델 = 기준과 같은 출력.
#     det 특징(10): 정지 물체 밀도 1 + 정지 물체 군 분포 5 + 차선 밀도 1 + 경계 밀도 1 + 거리 r/50 + [r > 30 m]
#     map 특징(18): 폴리라인 20 점에서 위 교사 특징 8 의 평균·최대 + 평균 거리 r/50 + [r > 30 m]
#   교사 대조(teacher_mode): 'real' 실제 / 'shuffle' 장면 순환 어긋남 표(C1 과 같은 표, 공여 표본의 교사 장) / 'zero' 교사 특징 0(거리 특징만 남음).
#   DN 쿼리(학습 전용)도 같은 인코더를 거치므로 같은 사전을 받는다(위치의 함수일 뿐 — GT 누출 없음).
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from mmdet.models import HEADS

from ..denoising.decoder_dn import SparseOneDecoderDN

__all__ = ["SparseOneDecoderDNTeacherPrior"]

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))   # projects/mmdet3d_plugin/models 는 링크 — 실제 경로 기준
GROUP = [0, 0, 0, 0, 0, 4, 2, 2, 1, 3]       # 10 클래스 → 차량·보행자·이륜·콘·방벽
R_FAR = 30.0


def _load_field(geom, calib):
    if os.path.join(_ROOT, "tools", "nusc_ggs_rerank") not in sys.path:
        sys.path.insert(0, os.path.join(_ROOT, "tools", "nusc_ggs_rerank"))
    import ggs_field as GF
    g = np.load(os.path.join(_ROOT, geom))
    toks = [str(t) for t in g["tokens"]]
    f = GF.teacher_field(toks, os.path.join(_ROOT, geom), os.path.join(_ROOT, calib))
    is_obj = f["slot"] < GF.K_OBJ
    moving = (np.linalg.norm(f["vel"], axis=-1) > 0) & is_obj
    cov = f["cov0"].astype(np.float64)
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    det = np.maximum(a * c - b * b, 1e-9)
    icov = np.stack([c / det, -b / det, a / det], -1)
    w_static = (is_obj & ~moving).astype(np.float32)
    grp = np.zeros(f["kind"].shape + (5,), np.float32)
    ob = np.where(is_obj, np.clip(f["kind"], 0, 9), 0)
    grp[..., :] = np.eye(5, dtype=np.float32)[np.array(GROUP)[ob]] * w_static[..., None]
    div = ((f["kind"] == GF.KIND_MAP_DIV) & ~is_obj).astype(np.float32)[..., None]
    bnd = ((f["kind"] == GF.KIND_MAP_BND) & ~is_obj).astype(np.float32)[..., None]
    chan = np.concatenate([w_static[..., None], grp, div, bnd], -1)
    op = np.where(f["valid"], f["op"], 0.0).astype(np.float32)
    return {t: i for i, t in enumerate(toks)}, dict(mean=f["mean0"].astype(np.float32), icov=icov.astype(np.float32), op=op, chan=chan.astype(np.float32))


@HEADS.register_module()
class SparseOneDecoderDNTeacherPrior(SparseOneDecoderDN):
    def __init__(self, teacher_prior=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(teacher_prior or {})
        self.tp_mode = cfg.get("teacher_mode", "real")
        if self.tp_mode not in ("real", "shuffle", "zero"):
            raise ValueError(f"teacher_mode {self.tp_mode}")
        self.tp_geom = cfg.get("geom", "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz")
        self.tp_calib = cfg.get("calib", "results/ggs_nusc_20261201/calib_teacher_geom_nusc.json")
        self.tp_donor = None
        if self.tp_mode == "shuffle":
            d = json.load(open(os.path.join(_ROOT, cfg["donor_file"])))
            if not d["checks"]["ok"]:
                raise RuntimeError("어긋남 표 검사 실패")
            self.tp_donor = d["donor"]
        if not ("det" in self.query_select and "map" in self.query_select):
            raise ValueError("det·map 쿼리 필요")
        hid = int(cfg.get("hidden", 128))
        self.tp_det_mlp = nn.Sequential(nn.Linear(10, hid), nn.ReLU(inplace=True), nn.Linear(hid, 256))
        self.tp_map_mlp = nn.Sequential(nn.Linear(18, hid), nn.ReLU(inplace=True), nn.Linear(hid, 256))
        for m in (self.tp_det_mlp, self.tp_map_mlp):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        self._tp_index, self._tp_np = None, None
        self._tp_batch = None
        self.det_anchor_encoder.register_forward_hook(self._hook_det)
        self.map_anchor_encoder.register_forward_hook(self._hook_map)

    # ---------- 교사 장
    def _ensure_field(self):
        if self._tp_index is None:
            self._tp_index, self._tp_np = _load_field(self.tp_geom, self.tp_calib)

    def _batch_field(self, tokens, device):
        self._ensure_field()
        rows = []
        for t in tokens:
            src = self.tp_donor[t] if self.tp_mode == "shuffle" else t
            if src not in self._tp_index:
                raise KeyError(f"교사 기하 없음: {src}")       # 대체 없음
            rows.append(self._tp_index[src])
        rows = np.asarray(rows)
        return {k: torch.as_tensor(v[rows], device=device) for k, v in self._tp_np.items()}

    def _feat(self, pts):
        """pts (B, Q, P, 2) 라이다 xy → 교사 특징 (B, Q, P, 8)."""
        F = self._tp_batch
        d = pts[:, :, :, None, :] - F["mean"][:, None, None]                    # (B,Q,P,K,2)
        ic = F["icov"][:, None, None]
        m = ic[..., 0] * d[..., 0] ** 2 + 2 * ic[..., 1] * d[..., 0] * d[..., 1] + ic[..., 2] * d[..., 1] ** 2
        w = (F["op"][:, None, None] * torch.exp(-0.5 * m)).clamp(max=0.99)    # (B,Q,P,K)
        out = torch.einsum("bqpk,bkc->bqpc", w, F["chan"])
        if self.tp_mode == "zero":
            out = torch.zeros_like(out)
        return out

    def _hook_det(self, module, inputs, output):
        if self._tp_batch is None:
            return output
        anc = inputs[0]
        xy = anc[..., :2].detach().float()
        f = self._feat(xy[:, :, None])[:, :, 0]
        r = xy.norm(dim=-1, keepdim=True)
        x = torch.cat([f, r / 50.0, (r > R_FAR).float()], -1)
        return output + self.tp_det_mlp(x).to(output.dtype)

    def _hook_map(self, module, inputs, output):
        if self._tp_batch is None:
            return output
        anc = inputs[0]
        B, Q = anc.shape[:2]
        pts = anc.detach().float().reshape(B, Q, -1, 2)
        f = self._feat(pts)
        r = pts.norm(dim=-1).mean(-1, keepdim=True)
        x = torch.cat([f.mean(2), f.max(2).values, r / 50.0, (r > R_FAR).float()], -1)
        emb, rest = output
        return emb + self.tp_map_mlp(x).to(emb.dtype), rest

    def forward(self, img, feature_maps, metas):
        im = metas.get("img_metas") if isinstance(metas, dict) else None
        if not isinstance(im, (list, tuple)) or not all(isinstance(m, dict) and "token" in m for m in im):
            raise RuntimeError("SparseOneDecoderDNTeacherPrior: img_metas[*]['token'] 가 필요하다(Collect meta_keys)")
        dev = feature_maps[0].device if isinstance(feature_maps, (list, tuple)) else img.device
        self._tp_batch = self._batch_field([m["token"] for m in im], dev)
        try:
            return super().forward(img, feature_maps, metas)
        finally:
            self._tp_batch = None
