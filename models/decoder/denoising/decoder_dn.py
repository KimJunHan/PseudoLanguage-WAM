# 수정(2026-11-26): 사용자 지시 "DiffusionDet/DN 식 상자 잡음 제거 관문(nuScenes 1단계, DN 끔/켬 2 갈래)" — 새 파일.
#
# [왜 DN 이 없었나] Sparse4D v3 의 DN 코드(get_dn_anchors/update_dn/cache_dn + 주의 마스크)는 원본 Sparse4DHead 전용이었고,
#   HiP-AD 통합 디코더(SparseOneDecoder)는 처음부터 이를 부르지 않았다(정리 전 코드에서도 get_dn_anchors 호출 없음, dn_metas 항상 None).
#   또 통합 디코더의 self-attention 은 MultiheadFlashAttention 이라 attn_mask 를 받지 않는다(assert). 그래서 10-15 정리에서
#   '쓰이지 않는 코드' 로 지웠다(버그·비용 때문이 아님). 기준선 SparseDrive-S 도 num_dn_groups=0 이다.
#
# [어떻게 붙였나 — 마스크 없이 누설이 구조적으로 불가능하게] DN 쿼리를 정합(일반) 쿼리 풀에 넣지 않는다.
#   부모 forward(정합 쿼리 전부)는 한 줄도 바꾸지 않고 그대로 돌고, DN 쿼리는 같은 계층 모듈(같은 가중치)을 따로 통과한다.
#   Sparse4D 의 마스크 규칙과 같은 정보 흐름:
#     - 정합 쿼리는 DN 쿼리를 보지 않는다(DN 은 정합 쿼리 텐서에 들어가지 않음 → 값이 DN 유무와 무관. 단 드롭아웃 난수 소비만 다름).
#     - gnn(검출 self-attention): DN 그룹 g 는 자기 그룹만 본다(그룹을 배치 차원으로 옮겨 계산 = Sparse4D 그룹 대각 마스크).
#     - temp_gnn: DN 쿼리는 이전 프레임 캐시 인스턴스(시간 키)만 본다(Sparse4D 는 시간 키가 있으면 마스크 없이 같은 계산).
#       시간 키가 없는 프레임은 그룹 내부 self-attention(Sparse4D 가 마스크로 하던 것).
#     - norm/ffn/deformable/refine/qwen_attn: 행별 연산이라 DN 행만 넣어도 같은 계산(qwen_attn 은 검출 구간 게이트를 쓴다).
#   시간 키(temp_gnn 의 key/key_pos)는 부모 forward 가 graph_model 을 부를 때 받아 둔다(같은 텐서, 같은 계층).
#   DN 계산은 부모 forward 끝(_stream_group_exit 직전, 은행 상태가 이 스트림 그룹 것일 때)에 한다.
#   inter_gnn 이 켜진 config 는 지원하지 않는다(검출 쿼리가 다른 과제 쿼리를 보는 규칙을 DN 에 어떻게 줄지 정하지 않음 → 즉시 실패).
#
# [손실] Sparse4D v3 와 같다: 계층별 focal(유효 DN = 양성 + 음성, avg_factor = 유효 수) + 양성 L1 상자(det_reg_weights, 품질 손실 없음).
#   단 barrier 방향 뒤집힘 허용(cls_allow_reverse)은 정합 쿼리 손실과 같게 적용한다(cls_target 을 넘김).
#   num_single_frame_decoder 계층부터는 시간 DN 이 바뀐 정답을 쓴다(Sparse4D 와 같음).
# [평가] DN 은 학습 전용. eval 모드에서는 부모 forward 그대로(추가 매개변수 없음 → state_dict·평가 config 가 DN 끔 모델과 같다).
import torch
import torch.nn as nn

from mmdet.core import reduce_mean
from mmdet.models import HEADS

from ..unified_decoder import SparseOneDecoder
from ..temporal_self_attn.separate_attn import SeparateAttention, TemporalSeparateAttention
from .target_dn import SparseBox3DTargetDN, CLS_NEG
from .bank_dn import DNInstanceBank

__all__ = ["SparseOneDecoderDN"]


@HEADS.register_module()
class SparseOneDecoderDN(SparseOneDecoder):
    def __init__(self, det_denoising=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(det_denoising or {})
        unknown = set(cfg) - {"enabled"}
        if unknown:
            raise ValueError(f"det_denoising 알 수 없는 키 {sorted(unknown)}")
        self.dn_enabled = bool(cfg.get("enabled", True))
        self._dn_ctx = None   # 검토 반영(11-26): enabled=False 에서도 forward 가 이 속성을 읽는다
        if not self.dn_enabled:
            return
        if not ("det" in self.query_select and "det" in self.task_select):
            raise ValueError("DN 은 det 쿼리·과제가 있어야 한다")
        if not isinstance(self.det_sampler, SparseBox3DTargetDN):
            raise ValueError(f"DN: det_sampler 가 SparseBox3DTargetDN 이 아니다({type(self.det_sampler).__name__})")
        if not isinstance(self.det_instance_bank, DNInstanceBank):
            raise ValueError(f"DN: det_instance_bank 가 DNInstanceBank 가 아니다({type(self.det_instance_bank).__name__})")
        if self.with_close_loop or self.plan_grad_isolation:
            raise ValueError("DN: 폐루프 은행·계획 기울기 격리와 함께 쓰지 않는다")
        if self.motion_in_task:
            raise ValueError("DN: motion 과제(검출 쿼리 → 모션 쿼리)와 함께 쓰는 규칙은 정하지 않았다(1단계 전용)")
        self._dn_sep = {}
        for i, op in enumerate(self.operation_order):
            layer = self.layers[i]
            if op == "gnn" and layer is not None:
                if not isinstance(layer, SeparateAttention):
                    raise ValueError(f"DN: gnn 계층 {i} 가 SeparateAttention 이 아니다")
                hit = [s for s, sep in enumerate(layer.separate_list) if "det" in sep]
                if len(hit) != 1 or list(layer.separate_list[hit[0]]) != ["det"]:
                    raise ValueError(f"DN: gnn 계층 {i} 에서 det 는 단독 그룹이어야 한다 {layer.separate_list}")
                self._dn_sep[i] = hit[0]
            elif op == "temp_gnn" and layer is not None:
                if not isinstance(layer, TemporalSeparateAttention):
                    raise ValueError(f"DN: temp_gnn 계층 {i} 가 TemporalSeparateAttention 이 아니다")
                hit = [s for s, q in enumerate(layer.query_list) if "det" in q]
                if len(hit) != 1 or list(layer.query_list[hit[0]]) != ["det"] or list(layer.key_list[hit[0]]) != ["det"]:
                    raise ValueError(f"DN: temp_gnn 계층 {i} 에서 det 는 단독(쿼리·키 모두 det)이어야 한다")
                self._dn_sep[i] = hit[0]
            elif op == "inter_gnn" and layer is not None:
                raise NotImplementedError("DN: inter_gnn 이 켜진 config 는 지원하지 않는다(위 머리 주석)")
        self._dn_ctx = None

    @property
    def motion_in_task(self):
        return "motion" in self.task_select

    # ------------------------------------------------------------------ 부모 forward 에 끼우는 곳 2 개
    def forward(self, img, feature_maps, metas):
        dn_on = self.dn_enabled and self.training
        if dn_on:
            fm = [feature_maps] if isinstance(feature_maps, torch.Tensor) else feature_maps
            self._dn_ctx = dict(feature_maps=fm, metas=metas, temp_keys={}, result=None, done=False)
        try:
            det_output, map_output, ego_output, plan_output, motion_output = super().forward(img, feature_maps, metas)
            if dn_on:
                if not self._dn_ctx["done"]:
                    raise RuntimeError("DN: 부모 forward 가 _stream_group_exit 를 부르지 않았다")
                det_output["dn"] = self._dn_ctx["result"]
        finally:
            self._dn_ctx = None
        return det_output, map_output, ego_output, plan_output, motion_output

    def graph_model(self, index, query, key=None, value=None, query_pos=None, key_pos=None, **kwargs):
        if self._dn_ctx is not None and self.operation_order[index] == "temp_gnn":
            self._dn_ctx["temp_keys"][index] = (key, value, key_pos, kwargs.get("num_temp_anchor_cumsum"))
        return super().graph_model(index, query, key, value, query_pos=query_pos, key_pos=key_pos, **kwargs)

    def _stream_group_exit(self, k, bank_idx):
        if self._dn_ctx is not None:
            self._dn_ctx["result"] = self._dn_forward(bank_idx)
            self._dn_ctx["done"] = True
        return super()._stream_group_exit(k, bank_idx)

    # ------------------------------------------------------------------ DN 쿼리 계산
    def _dn_self_attn(self, attn, decouple, feat, embed, G, K):
        """SeparateAttention 의 det 그룹 계산(키 없음)을 DN 그룹마다(배치 차원) 한다."""
        B = feat.shape[0]
        q = feat.reshape(B * G, K, -1)
        pos = embed.reshape(B * G, K, -1)
        if decouple:
            out = self.fc_after(attn(query=torch.cat([q, pos], dim=-1), value=self.fc_before(q), query_pos=None))
        else:
            out = attn(query=q, value=q, query_pos=pos)
        return out.reshape(B, G * K, -1)

    def _dn_forward(self, bank_idx):
        ctx = self._dn_ctx
        metas, feature_maps = ctx["metas"], ctx["feature_maps"]
        bank = self.det_instance_bank_list[bank_idx]
        sampler = self.det_sampler
        gt_cls, gt_box = metas["gt_labels_3d"], metas["gt_bboxes_3d"]
        gt_ids = None
        if sampler.num_temp_dn_groups > 0:
            gt_ids = [torch.as_tensor(m["instance_id"]) for m in metas["img_metas"]]
            for b, (i, c) in enumerate(zip(gt_ids, gt_cls)):
                if len(i) != len(c):
                    raise RuntimeError(f"DN: 표본 {b} instance_id {len(i)} 개 ≠ GT {len(c)} 개")
        dn = sampler.get_dn_anchors(gt_cls, gt_box, gt_ids)
        if dn is None:
            bank.dn_metas = None   # [고침] 낡은 캐시를 다음 프레임에 쓰지 않는다(bank_dn.py 머리 주석)
            return None
        G, K = sampler.num_dn_groups, dn["K"]
        ref = bank.instance_feature
        B = dn["anchor"].shape[0]
        A = bank.anchor.shape[-1]
        anchor = dn["anchor"].to(ref.dtype)
        if anchor.shape[-1] < A:
            anchor = torch.cat([anchor, anchor.new_zeros(B, anchor.shape[1], A - anchor.shape[-1])], dim=-1)
        feat = ref.new_zeros(B, anchor.shape[1], ref.shape[-1])      # Sparse4D 와 같은 0 초기 특징
        embed = self.det_anchor_encoder(anchor)
        time_interval = bank.dn_time_interval

        qwen = self.qwen_token_attn
        qh = metas.get("qwen_hidden") if isinstance(metas, dict) else None
        kv = None
        if qwen is not None and "qwen_attn" in self.operation_order:
            if qh is None:
                raise RuntimeError("DN: qwen_attn 이 있는데 qwen_hidden 이 없다")
            if anchor.shape[1] > int(qwen.seg_bounds[0]):
                raise RuntimeError(f"DN 쿼리 {anchor.shape[1]} 개가 qwen 게이트 검출 구간 {qwen.seg_bounds[0]} 을 넘는다")
            qm, qt = metas.get("qwen_mask"), metas.get("qwen_type")
            kv, kv_t = qwen.project_kv(qh, qwen_type=qt, dtype=feat.dtype)
            mask_all_valid = qm is None or bool(qm.bool().all())

        preds, clss = [], []
        targets = [dict(reg=dn["reg_target"], cls=dn["cls_target"], valid=dn["valid"])]
        id_target = dn["id_target"]
        cls_target_now, valid_now = dn["cls_target"], dn["valid"]
        deform_i = refine_i = 0
        qwen_layer_idx = 0
        for i, op in enumerate(self.operation_order):
            layer = self.layers[i]
            if layer is None and op != "qwen_attn":
                continue
            if op in ("concat", "split", "inter_gnn"):
                continue   # inter_gnn 은 __init__ 에서 None 만 허용(여기 오면 layer None 이라 위에서 이미 넘어감)
            elif op == "gnn":
                s = self._dn_sep[i]
                feat = self._dn_self_attn(layer.attns[s], layer.decouple_list[s], feat, embed, G, K)
            elif op == "temp_gnn":
                s = self._dn_sep[i]
                key, value, key_pos, tcs = ctx["temp_keys"][i]
                if key is None or tcs is None:
                    # 시간 키 없음: 부모는 key=query(정합 풀 self-attention). DN 은 Sparse4D 처럼 그룹 내부만 본다.
                    feat = self._dn_self_attn(layer.attns[s], layer.decouple_list[s], feat, embed, G, K)
                else:
                    qi = layer.query_select.index("det")
                    s2, e2 = int(tcs[qi]), int(tcs[qi + 1])
                    k_ = key[:, s2:e2]
                    v_ = value[:, s2:e2] if value is not None else None
                    kp = key_pos[:, s2:e2] if key_pos is not None else None
                    if k_.shape[1] == 0:
                        feat = self._dn_self_attn(layer.attns[s], layer.decouple_list[s], feat, embed, G, K)
                    elif layer.decouple_list[s]:
                        feat = self.fc_after(layer.attns[s](
                            query=torch.cat([feat, embed], dim=-1), key=torch.cat([k_, kp], dim=-1),
                            value=self.fc_before(v_) if v_ is not None else None, query_pos=None, key_pos=None))
                    else:
                        feat = layer.attns[s](query=feat, key=k_, value=v_, query_pos=embed, key_pos=kp)
            elif op in ("norm", "ffn"):
                feat = layer["det"](feat) if isinstance(layer, nn.ModuleDict) else layer(feat)
            elif op == "qwen_attn":
                if qwen is not None and qh is not None:
                    feat = qwen(feat, qh, qm, layer_idx=qwen_layer_idx, kv=kv, mask_all_valid=mask_all_valid,
                                **({} if qt is None else {"qwen_type": kv_t}))
            elif op == "deformable":
                feat = self.det_deformable[deform_i](feat, anchor, embed, feature_maps, metas)
                deform_i += 1
            elif op == "refine":
                qwen_layer_idx += 1
                anchor, cls, _ = self.det_refine[refine_i](feat, anchor, embed, time_interval=time_interval, return_cls=True)
                preds.append(anchor)
                clss.append(cls)
                if (len(preds) == self.num_single_frame_decoder and sampler.num_temp_dn_groups > 0
                        and bank.dn_metas is not None and bank.mask is not None):
                    full_gt = sampler.encode_full_gt(gt_cls, gt_box, gt_ids, anchor.device)
                    feat, anchor, reg_t, cls_t, val_t, id_target = sampler.update_dn(
                        dn, feat, anchor, bank.dn_metas, bank.mask, full_gt)
                    targets.append(dict(reg=reg_t, cls=cls_t, valid=val_t))
                    cls_target_now, valid_now = cls_t, val_t
                embed = self.det_anchor_encoder(anchor)
                refine_i += 1
            else:
                raise NotImplementedError(f"DN: {op}")
        bank.dn_metas = sampler.cache_dn(feat, anchor, cls_target_now, valid_now, id_target, K)
        return dict(prediction=preds, classification=clss, targets=targets, switch=self.num_single_frame_decoder)

    # ------------------------------------------------------------------ 손실
    def loss(self, det_output, map_output, ego_output, plan_output, motion_output, data):
        losses = super().loss(det_output, map_output, ego_output, plan_output, motion_output, data)
        if self.dn_enabled and self.training:
            if "dn" not in det_output:
                raise RuntimeError("DN: 학습인데 det_output 에 dn 이 없다")
            losses.update(self.loss_det_dn(det_output["dn"], det_output["classification"][0]))
        return losses

    def loss_det_dn(self, dn, ref):
        out = {}
        nl = len(self.det_refine)
        if dn is None:   # 배치 전체에 GT 없음: 같은 키를 0 으로(로그 키 일관), 기울기 없음
            z = ref.sum() * 0.0
            for k in range(nl):
                # 수정(2026-11-27): DDP 최종 학습 대비 — 다른 rank 는 계층마다 reduce_mean(all_reduce)을 1 회 부르므로
                #   이 rank 도 같은 횟수를 불러 집합 통신 순서를 맞춘다(안 맞추면 교착·엉뚱한 텐서 평균). 값 0 을 내므로 다른 rank 의
                #   avg_factor 는 (유효 수 합)/world 로 Sparse4D·정합 손실과 같은 규약. 1 GPU 에서는 항등(관문 결과와 같음).
                reduce_mean(ref.new_zeros(()).float())
                out[f"det_loss_cls_dn_{k}"] = z
                out[f"det_loss_box_dn_{k}"] = z
            return out
        nr = len(self.det_reg_weights)
        num_cls = ref.shape[-1]
        for k, (cls, reg) in enumerate(zip(dn["classification"], dn["prediction"])):
            cls, reg = cls.float(), reg.float()
            t = dn["targets"][1] if (len(dn["targets"]) > 1 and k >= dn["switch"]) else dn["targets"][0]
            valid = t["valid"].flatten()
            vidx = valid.nonzero(as_tuple=True)[0]
            ct = t["cls"].flatten()[vidx]
            num = reduce_mean(valid.sum().to(cls.dtype)).clamp(min=1.0)
            ct_focal = torch.where(ct >= 0, ct, torch.full_like(ct, num_cls))   # 음성 → 배경 번호(정합 손실과 같은 규약)
            c = cls.flatten(0, 1)[vidx]
            if getattr(self, "det_cls_class_weights", None) is not None:
                w = self._det_cls_w.to(c.dtype)[ct_focal.clamp(max=self._det_cls_w.numel() - 1)]
                out[f"det_loss_cls_dn_{k}"] = self.loss_det_cls(c, ct_focal, weight=w, avg_factor=num)
            else:
                out[f"det_loss_cls_dn_{k}"] = self.loss_det_cls(c, ct_focal, avg_factor=num)
            pidx = (ct >= 0).nonzero(as_tuple=True)[0]
            r = reg.flatten(0, 1)[vidx][pidx][..., :nr]
            rt = t["reg"].flatten(0, 1)[vidx][pidx][..., :nr].to(r.dtype)
            w = r.new_tensor(self.det_reg_weights)[None].expand(r.shape[0], -1)
            reg_loss = self.loss_det_reg(r, rt, weight=w, avg_factor=num, prefix="det_", suffix=f"_dn_{k}",
                                         quality=None, cls_target=ct[pidx])
            out.update(reg_loss)
        return out
