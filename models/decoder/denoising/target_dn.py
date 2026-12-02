# 수정(2026-11-26): 사용자 지시 "DiffusionDet/DN 식 상자 잡음 제거 관문" — 새 파일.
#   검출 잡음 제거(DN) 쿼리의 정답 생성·시간 DN 갱신·캐시. Sparse4D v3 원본(archive/refactor_20261015/pre_refactor_snapshot/models/det/target.py
#   의 get_dn_anchors / update_dn / cache_dn)을 옮기고 아래 원인을 고쳤다(원본 동작과 다른 곳은 모두 [고침] 주석).
#     [고침1] 시간 DN 의 정답을 "현재 프레임 DN 정답 목록(max_dn_gt 로 잘린 32 개)" 이 아니라 "현재 프레임 GT 전체" 에서 ID 로 찾는다.
#             원본은 잘린 목록에 없는 물체(실제로 있음)를 배경(음성)으로 학습시켰다(GT 가 32 개를 넘는 프레임에서 거짓 음성).
#     [고침2] 음성·패딩 표시를 정수 하나(-3/-1)로 섞지 않고 cls(-1=패딩, -3=음성, ≥0=양성)·valid 를 일관되게 유지한다.
#             원본은 시간 갱신 뒤 '못 찾은 양성' 을 -1(패딩 표시)인데 valid=True 로 두어 의미가 섞였다(손실에서는 음성으로 쓰였다 → 여기서는 -3 으로 명시).
#     [고침3] 시간 패딩 위치의 ID·cls 를 0(=실제 ID 0, 클래스 0 car) 이 아니라 -1 로 채운다(valid=False 라 손실 영향은 원본과 같다).
#     [고침4] 정답 상자 비유한 값은 조용히 넘기지 않고 멈춘다(데이터셋이 속도 NaN 을 0 으로 이미 정리 — dataset.py get_ann_info).
#   정합(DN 앵커 ↔ GT)은 원본과 같은 헝가리안(표본·그룹마다)이고, 비용 행렬을 한 번에 CPU 로 옮겨 스레드 풀로 푼다(lsa_many, 결과 동일).
import numpy as np
import torch
import torch.nn.functional as F

from mmdet.core.bbox.builder import BBOX_SAMPLERS

from ...common.sync_free import gather_to_host, lsa_many
from ...head.detection_tracking.target import SparseBox3DTarget

__all__ = ["SparseBox3DTargetDN"]

CLS_PAD = -1   # 패딩(손실 제외, valid=False)
CLS_NEG = -3   # 음성 DN(배경으로 학습, valid=True)


@BBOX_SAMPLERS.register_module()
class SparseBox3DTargetDN(SparseBox3DTarget):
    """SparseBox3DTarget + 검출 DN. 헝가리안 정합(sample/prepare/build) 은 부모 그대로(DN 이 정합 쿼리에 영향 없음)."""

    def __init__(self, num_dn_groups=5, num_temp_dn_groups=3, dn_noise_scale=0.5, max_dn_gt=32, add_neg_dn=True, **kwargs):
        # 부모(BaseTargetWithDenoising)는 DN 을 켜면 멈추도록 되어 있으므로 0 을 넘기고 이 클래스가 DN 값을 들고 있는다.
        super().__init__(num_dn_groups=0, num_temp_dn_groups=0, **kwargs)
        num_dn_groups, num_temp_dn_groups = int(num_dn_groups), int(num_temp_dn_groups)
        if num_dn_groups < 1 or not 0 <= num_temp_dn_groups <= num_dn_groups:
            raise ValueError(f"num_dn_groups={num_dn_groups}, num_temp_dn_groups={num_temp_dn_groups}")
        if int(max_dn_gt) < 1:
            raise ValueError(f"max_dn_gt={max_dn_gt} 는 1 이상이어야 한다(0 = 전체는 지원하지 않음 — 쿼리 수가 GT 수에 따라 무한정 커짐)")
        self.num_dn_groups = num_dn_groups
        self.num_temp_dn_groups = num_temp_dn_groups
        self.dn_noise_scale = dn_noise_scale
        self.max_dn_gt = int(max_dn_gt)
        self.add_neg_dn = bool(add_neg_dn)

    # ------------------------------------------------------------------ 정답 생성
    def get_dn_anchors(self, cls_target, box_target, gt_instance_id=None):
        """cls_target/box_target: 표본별 GT(라벨 (n,), 상자 (n, 9)). gt_instance_id: 표본별 (n,) 또는 None.
        반환 None(배치 전체에 GT 없음) 또는 dict:
          anchor (B, G*K, 10) 잡음 앵커(부호화 공간), reg_target (B, G*K, 10), cls_target (B, G*K) long(≥0 양성, -3 음성, -1 패딩),
          valid (B, G*K) bool, id_target (B, G*K) long(-1 없음) 또는 None, K(그룹당 쿼리 수 = 2·max_gt 또는 max_gt)."""
        if self.num_temp_dn_groups > 0 and gt_instance_id is None:
            raise RuntimeError("num_temp_dn_groups>0 인데 GT instance_id 가 없다(img_metas['instance_id'] 를 Collect 하는지 확인)")
        if self.num_temp_dn_groups <= 0:
            gt_instance_id = None
        cls_target = [x[: self.max_dn_gt] for x in cls_target]
        box_target = [x[: self.max_dn_gt] for x in box_target]
        if gt_instance_id is not None:
            gt_instance_id = [x[: self.max_dn_gt] for x in gt_instance_id]
        max_gt = max(len(x) for x in cls_target)
        if max_gt == 0:
            return None
        device = box_target[0].device if len(box_target[0]) else next(b.device for b in box_target if len(b))
        cls_t = torch.stack([F.pad(x.to(device).long(), (0, max_gt - x.shape[0]), value=CLS_PAD) for x in cls_target])
        box_t = self.encode_reg_target(box_target, device)
        box_t = torch.stack([F.pad(x, (0, 0, 0, max_gt - x.shape[0])) for x in box_t])
        box_t = torch.where(cls_t[..., None] == CLS_PAD, box_t.new_tensor(0), box_t)
        if not bool(torch.isfinite(box_t).all()):   # [고침4]
            raise RuntimeError("DN: GT 상자 부호화 값에 비유한 값이 있다(데이터 정리 확인)")
        if gt_instance_id is not None:
            id_t = torch.stack([F.pad(x.to(device).long(), (0, max_gt - x.shape[0]), value=-1) for x in gt_instance_id])

        bs, num_gt, state_dims = box_t.shape
        G = self.num_dn_groups
        cls_g = cls_t.tile(G, 1)            # (G*B, M) — 원본과 같은 그룹 우선 배치(나중에 (B, G, ...) 로 되돌림)
        box_g = box_t.tile(G, 1, 1)
        id_g = id_t.tile(G, 1) if gt_instance_id is not None else None

        scale = box_g.new_tensor(self.dn_noise_scale)
        noise = (torch.rand_like(box_g) * 2 - 1) * scale
        dn_anchor = box_g + noise
        K = num_gt
        if self.add_neg_dn:
            noise_neg = torch.rand_like(box_g) + 1
            flag = torch.where(torch.rand_like(box_g) > 0.5, noise_neg.new_tensor(1), noise_neg.new_tensor(-1))
            noise_neg = noise_neg * flag * scale
            dn_anchor = torch.cat([dn_anchor, box_g + noise_neg], dim=1)
            K = num_gt * 2

        # 원본과 같은 헝가리안: 비용 = sampler 의 _box_cost(가중치 1, reg_weights·box_weight 곱) — 패딩 GT 열도 원본처럼 포함
        cost = torch.sum(torch.abs(dn_anchor[:, :, None] - box_g[:, None]) * box_g.new_tensor(self.reg_weights), dim=-1) \
            * self.box_weight                                                   # (G*B, K, M)
        host = gather_to_host([cost])[0]
        assigns = lsa_many([host[i] for i in range(host.shape[0])])
        rows = np.concatenate([np.full(len(a[0]), i) for i, a in enumerate(assigns)])
        a_idx = np.concatenate([a[0] for a in assigns])
        g_idx = np.concatenate([a[1] for a in assigns])
        rows_t = torch.as_tensor(rows, dtype=torch.long, device=device)
        a_t = torch.as_tensor(a_idx, dtype=torch.long, device=device)
        g_t = torch.as_tensor(g_idx, dtype=torch.long, device=device)

        dn_box_target = torch.zeros_like(dn_anchor)
        dn_cls_target = torch.full(dn_anchor.shape[:2], CLS_NEG, dtype=torch.long, device=device)
        dn_box_target[rows_t, a_t] = box_g[rows_t, g_t]
        dn_cls_target[rows_t, a_t] = cls_g[rows_t, g_t]
        if id_g is not None:
            dn_id_target = torch.full(dn_anchor.shape[:2], -1, dtype=torch.long, device=device)
            dn_id_target[rows_t, a_t] = id_g[rows_t, g_t]
        # 원본 valid 규칙: 양성(정합된 GT 가 패딩이 아님) 또는 '그 자리의 원래 GT 가 패딩이 아닌' 음성.
        #   (원본: valid = (dn_cls>=0) | ((원래 cls>=0) & dn_cls==-3), 원래 cls 는 양·음 두 절반에 같은 GT 순서로 반복)
        src_cls = torch.cat([cls_g, cls_g], dim=1) if self.add_neg_dn else cls_g
        valid = (dn_cls_target >= 0) | ((src_cls >= 0) & (dn_cls_target == CLS_NEG))
        # 패딩 GT 에 정합된 앵커: 원본은 cls=-1(패딩) → valid False. 여기서도 같다(dn_cls_target 에 -1 이 들어감).

        def regroup(x):
            return x.reshape(G, bs, K, *x.shape[2:]).transpose(0, 1).flatten(1, 2)

        out = dict(anchor=regroup(dn_anchor), reg_target=regroup(dn_box_target), cls_target=regroup(dn_cls_target),
                   valid=regroup(valid), id_target=regroup(dn_id_target) if id_g is not None else None, K=K)
        return out

    # ------------------------------------------------------------------ 시간 DN
    def encode_full_gt(self, cls_target, box_target, gt_instance_id, device):
        """[고침1] 시간 DN 정답용: 표본별 GT 전체(잘라내지 않음)를 (B, Nmax) 로 패딩. 반환 (cls (B,N), box (B,N,10), id (B,N))."""
        n = max(max(len(x) for x in cls_target), 1)
        cls = torch.stack([F.pad(x.to(device).long(), (0, n - len(x)), value=CLS_PAD) for x in cls_target])
        box = self.encode_reg_target(box_target, device)
        box = torch.stack([F.pad(x, (0, 0, 0, n - len(x))) for x in box])
        if not bool(torch.isfinite(box).all()):   # [고침4] 검토 반영(11-26): 시간 정답용 GT 전체에도 같은 검사
            raise RuntimeError("DN: 시간 정답용 GT 상자 부호화 값에 비유한 값이 있다(데이터 정리 확인)")
        ids = torch.stack([F.pad(x.to(device).long(), (0, n - len(x)), value=-2) for x in gt_instance_id])  # -2: 어떤 캐시 ID 와도 안 맞음
        valid_ids = ids[ids >= 0]
        if valid_ids.numel():
            for b in range(ids.shape[0]):
                v = ids[b][ids[b] >= 0]
                if v.numel() != torch.unique(v).numel():
                    raise RuntimeError(f"DN: 표본 {b} 의 GT instance_id 가 중복된다 — 시간 DN 정답이 모호하다")
        return cls, box, ids

    def update_dn(self, dn, dn_feat, dn_anchor, temp, temporal_valid_mask, full_gt):
        """시간 DN: 앞 num_temp_dn_groups 그룹을 이전 프레임 DN 인스턴스(현재 좌표로 투영됨)로 바꾸고 정답을 ID 로 다시 단다.
        dn: get_dn_anchors 결과(현재 프레임). dn_feat (B, G*K, C), dn_anchor (B, G*K, A).
        temp: 은행 캐시 dict(feat (B,Gt,Kt,C), anchor (B,Gt,Kt,A), cls (B,Gt,Kt), valid (B,Gt,Kt), id (B,Gt,Kt)).
        temporal_valid_mask: (B,) bool — 시간 간격이 유효한 표본(은행 mask). full_gt = encode_full_gt 결과.
        반환 (dn_feat, dn_anchor, reg_target, cls_target, valid, id_target) 모두 (B, G*K, ...)."""
        B, NK = dn_feat.shape[:2]
        G, K = self.num_dn_groups, dn["K"]
        Gt = temp["feat"].shape[1]
        Kt = temp["feat"].shape[2]
        if Gt != self.num_temp_dn_groups or temp["feat"].shape[0] != B:
            raise RuntimeError(f"DN 시간 캐시 모양 {tuple(temp['feat'].shape)} 가 B={B}, Gt={self.num_temp_dn_groups} 와 맞지 않는다")
        cur = [dn_feat.reshape(B, G, K, -1), dn_anchor.reshape(B, G, K, -1), dn["reg_target"].reshape(B, G, K, -1),
               dn["cls_target"].reshape(B, G, K), dn["valid"].reshape(B, G, K), dn["id_target"].reshape(B, G, K)]

        # [고침1] 캐시 양성의 정답 = 현재 프레임 GT 전체에서 같은 ID. 없으면 음성(물체가 사라짐/범위 밖).
        g_cls, g_box, g_id = full_gt
        t_id = temp["id"]
        t_pos = (temp["cls"] >= 0) & (t_id >= 0) & temp["valid"]
        eq = t_id.reshape(B, -1, 1) == g_id[:, None, :]                       # (B, Gt*Kt, N)
        found = eq.any(-1).reshape(B, Gt, Kt) & t_pos
        j = eq.float().argmax(-1)                                             # (B, Gt*Kt)
        t_box = torch.gather(g_box, 1, j[..., None].expand(-1, -1, g_box.shape[-1])).reshape(B, Gt, Kt, -1)
        t_lab = torch.gather(g_cls, 1, j).reshape(B, Gt, Kt)
        t_reg = torch.where(found[..., None], t_box, torch.zeros_like(t_box))
        t_cls = torch.where(found, t_lab, torch.where(temp["valid"], torch.full_like(t_lab, CLS_NEG), torch.full_like(t_lab, CLS_PAD)))
        t_valid = temp["valid"]
        t_idt = torch.where(found, t_id, torch.full_like(t_id, -1))
        tmp = [temp["feat"], temp["anchor"], t_reg, t_cls, t_valid, t_idt]
        fill = [0, 0, 0, CLS_PAD, False, -1]   # [고침3]

        out = []
        m = temporal_valid_mask.bool()
        for t, c, f in zip(tmp, cur, fill):
            if Kt < K:
                pad = (0, K - Kt) if t.dim() == 3 else (0, 0, 0, K - Kt)
                t = F.pad(t, pad, value=f) if t.dtype != torch.bool else F.pad(t.to(torch.uint8), pad, value=int(f)).bool()
            else:
                t = t[:, :, :K]
            mk = m.view(B, 1, 1, *([1] * (t.dim() - 3)))
            t = torch.where(mk, t.to(c.dtype), c[:, :Gt])
            out.append(torch.cat([t, c[:, Gt:]], dim=1).flatten(1, 2))
        return tuple(out)

    def cache_dn(self, dn_feat, dn_anchor, cls_target, valid, id_target, K):
        """원본과 같은 규칙: G 그룹 중 무작위 num_temp_dn_groups 개를 다음 프레임용으로 보관(detach). 반환 dict 또는 None."""
        if self.num_temp_dn_groups <= 0:
            return None
        if id_target is None:
            raise RuntimeError("DN cache: id_target 이 없다")
        B = dn_feat.shape[0]
        G = self.num_dn_groups
        sel = (torch.randperm(G) < self.num_temp_dn_groups).to(dn_anchor.device)
        return dict(
            feat=dn_feat.detach().reshape(B, G, K, -1)[:, sel],
            anchor=dn_anchor.detach().reshape(B, G, K, -1)[:, sel],
            cls=cls_target.reshape(B, G, K)[:, sel],
            valid=valid.reshape(B, G, K)[:, sel],
            id=id_target.reshape(B, G, K)[:, sel],
        )
