# 수정(2026-11-24): 사용자 지시 "레이더 교사 예측 증류의 헝가리안 정합이 교사 확률을 보지 않아 배경 정답이 학생의 확신 질의를 가져가는
#   문제를 지도·검출 모두 고친다(기존 파일·실행 중 학습 불변, 새 클래스로)" — 새 파일. 근거·기대 효과: docs/nusc_softmatch_distill_20261124.md.
#   PerceptionDistillSparseDetector(models/distill/perception_distill.py, 수정 없음)를 상속하고 정합(_assign) 하나만 바꾼다.
#   - 종전: 교사 상위 K(검출 100·지도 50) 정답의 분류 비용 = GT 손실과 같은 표본기의 (pos_c − neg_c)[argmax 라벨] × 가중치.
#     교사 점수가 0.1 미만인 '거의 배경' 정답도 argmax 라벨 하나로 확신 질의(p≈1, 비용 ≈ −3.4×가중치)에 큰 이득을 줘 실제 교사 정답과
#     같은 무게로 경쟁 → 학생 확신 질의가 배경 정답에 짝지어지고 그 질의에 교사 확률 ≈ 0.01 이 분류 정답으로 들어간다(점수 천장).
#   - 변경: 분류 비용 = 교사 확률 가중 합 Σ_c t_c·(pos_c − neg_c) × 가중치. t 가 원-핫이면 종전 비용과 비트까지 같다
#     (t_c = 0 인 항은 torch.where 로 정확히 0 으로 두어 inf·NaN 이 섞이지 않게 하고, 남는 한 항은 d × 1 = d; 원소 하나만 0 이 아닌 합은 정확).
#     선·상자 회귀 비용, 비용 후처리(검출: −inf·NaN → 1e8, 지도: nan_to_num), 정합 이후(cost_mats·index_arrays·build)·손실은 모두 종전 그대로.
#     비용 계산은 no_grad(종전은 그래프를 만든 뒤 detach — 값 같음, 중간 텐서 메모리만 줄어듦).
#   - 기록 키(손실 아님, 마지막 층): distill_t_det_conf_junk_frac · distill_t_map_conf_junk_frac
#     = 학생 점수(분류 max sigmoid) > 0.5 인 짝지어진 질의 중, 짝 교사 정답의 최대 클래스 확률 < 0.1 인 비율(배경 정답에 확신 질의가 짝지어진 비율).
#     검출의 학생 점수는 분류 max sigmoid 만 쓴다(centerness 곱 없음 — 정합 비용이 보는 값과 같은 것).
import torch

from mmdet.models import DETECTORS

from .perception_distill import PerceptionDistillSparseDetector
from ..common.sync_free import gather_to_host, lsa_many, to_device_async_many, block_transpose, const_like

__all__ = ["SoftMatchPerceptionDistillSparseDetector"]


def _soft_cls_cost(pos, neg, sid, prob):
    """pos·neg (bs, Q, C) 표본기 focal 비용 항, sid (N,) 정답별 표본 번호, prob (N, C) 교사 확률 → (N, Q) = Σ_c prob_c·(pos_c − neg_c).
    prob_c = 0 인 항은 정확히 0(곱하지 않음) → 원-핫이면 (pos − neg)[sid, :, label] 과 비트까지 같다(inf·NaN 포함)."""
    d = (pos - neg)[sid]                                                   # (N, Q, C) — 원소별 뺄셈은 종전 gather 뒤 뺄셈과 같은 값
    w = prob.to(d.dtype)[:, None, :]
    term = torch.where(w > 0, d * w, torch.zeros((), dtype=d.dtype, device=d.device))
    return term.sum(-1)


@DETECTORS.register_module()
class SoftMatchPerceptionDistillSparseDetector(PerceptionDistillSparseDetector):
    # ------------------------------------------------------------------ 표본기 prepare 대체(분류 비용만 교사 확률 가중)
    @staticmethod
    def _det_prepare_soft(S, cls_pred, box_pred, cls_target, gt, prob):
        """SparseBox3DTarget.prepare(models/head/detection_tracking/target.py) 와 같은 식·같은 연산 순서·같은 반환 형식.
        바뀌는 것은 cls_cost 한 줄: (pos − neg)[sid, :, labels] → Σ_c prob_c (pos_c − neg_c)."""
        if prob.shape[0] != gt["labels"].shape[0]:
            raise RuntimeError(f"검출 교사 확률 행 {prob.shape[0]} != 정답 수 {gt['labels'].shape[0]}")
        with torch.no_grad():
            sid = gt["sid"]
            cls_sig = cls_pred.sigmoid()
            neg_cost = -(1 - cls_sig + S.eps).log() * (1 - S.alpha) * cls_sig.pow(S.gamma)
            pos_cost = -(cls_sig + S.eps).log() * S.alpha * (1 - cls_sig).pow(S.gamma)
            cls_cost = _soft_cls_cost(pos_cost, neg_cost, sid, prob) * S.cls_weight           # (N, num_pred)
            box_cost = (
                torch.sum(
                    torch.abs(box_pred[sid] - gt["box"][:, None])
                    * gt["weights"][:, None]
                    * const_like(box_pred, S.reg_weights),
                    dim=-1,
                )
                * S.box_weight
            )
            cost = (cls_cost + box_cost).detach()
            cost = torch.where(torch.isneginf(cost) | torch.isnan(cost), const_like(cost, 1e8), cost)
        return dict(costs=[block_transpose(cost, gt)], cls_pred=cls_pred, box_pred=box_pred, cls_target=cls_target, gt=gt)

    @staticmethod
    def _map_prepare_soft(S, cls_preds, pts_preds, cls_targets, gt, prob):
        """SparsePoint3DTarget.prepare(일괄 경로) + MapQueriesCost.packed(models/head/online_map/match_cost.py) 와 같은 식·순서·반환 형식.
        바뀌는 것은 cls_cost 한 줄(검출과 같음). 선 비용(smooth-L1, 순열 최소, GT 묶음 256)은 그대로 옮겨 적었다."""
        C = S.assigner.cost
        if not C.packed_supported():
            raise RuntimeError("지도 정합 비용 설정이 일괄 경로(packed)를 지원하지 않는다 — 교사 확률 정합 미구현 설정")
        if prob.shape[0] != gt["labels"].shape[0]:
            raise RuntimeError(f"지도 교사 확률 행 {prob.shape[0]} != 정답 수 {gt['labels'].shape[0]}")
        with torch.no_grad():
            lines = S.normalize_line(pts_preds)
            gt_lines, gt_sid = gt["pts_norm"], gt["sid"]
            cc = C.cls_cost
            p = cls_preds.sigmoid()
            neg_cost = -(1 - p + cc.eps).log() * (1 - cc.alpha) * p.pow(cc.gamma)
            pos_cost = -(p + cc.eps).log() * cc.alpha * (1 - p).pow(cc.gamma)
            cls_cost = _soft_cls_cost(pos_cost, neg_cost, gt_sid, prob) * cc.weight              # (N, Q)
            rc = C.reg_cost
            n_gt, num_q = gt_lines.shape[0], lines.shape[1]
            num_pts = lines.shape[-1] // 2
            num_perm, dim = gt_lines.shape[1], gt_lines.shape[2]
            reg_cost = lines.new_empty((n_gt, num_q))
            perm_idx = torch.empty((n_gt, num_q), dtype=torch.long, device=lines.device)
            for s in range(0, n_gt, C.PACKED_GT_CHUNK):
                e = min(s + C.PACKED_GT_CHUNK, n_gt)
                pred = lines[gt_sid[s:e]][:, :, None, :].expand(e - s, num_q, num_perm, dim)
                g = gt_lines[s:e][:, None, :, :].expand(e - s, num_q, num_perm, dim)
                dist_mat = torch.nn.functional.smooth_l1_loss(pred, g, reduction="none", beta=rc.beta).sum(-1)
                dist_mat = dist_mat / num_pts
                dist_mat, pm = torch.min(dist_mat, 2)
                reg_cost[s:e] = dist_mat * rc.weight
                perm_idx[s:e] = pm
            cost = torch.nan_to_num(cls_cost + reg_cost)
        return dict(costs=[block_transpose(cost.detach(), gt)], perm=perm_idx, gt=gt, cls_preds=cls_preds, pts_preds=pts_preds,
                    cls_targets=cls_targets)

    # ------------------------------------------------------------------ 정합(부모 _assign 과 같은 흐름, prepare 두 곳만 교체)
    def _assign(self, s_det, s_map, pdet, pmap):
        dec = self.head.onedecoder_head
        jobs = []
        nd = len(dec.det_reg_weights)
        nm = len(dec.map_reg_weights)
        det_gt = dec.det_sampler.pack_gt(pdet["labels"], pdet["boxes"], s_det["prediction"][0].device)
        map_gt = dec.map_sampler.pack_gt(pmap["labels"], pmap["lines"], s_map["prediction"][0].device)
        if map_gt is None:
            raise RuntimeError("지도 표본기 일괄 경로가 지원되지 않는 설정 — 증류 정답 형식 확인")
        d_prob = pdet["prob"].flatten(0, 1)    # (B·K, C) — pack_gt 가 이어 붙인 순서(표본마다 K 개, 표본 순)와 같다
        m_prob = pmap["prob"].flatten(0, 1)
        for l in self._layer_ids(len(s_det["classification"])):
            cls, reg = s_det["classification"][l], s_det["prediction"][l][..., :nd]
            jobs.append(("det", l, dec.det_sampler,
                         self._det_prepare_soft(dec.det_sampler, cls, reg, pdet["labels"], det_gt, d_prob)))
        for l in self._layer_ids(len(s_map["classification"])):
            cls, reg = s_map["classification"][l], s_map["prediction"][l][..., :nm]
            jobs.append(("map", l, dec.map_sampler,
                         self._map_prepare_soft(dec.map_sampler, cls, reg, pmap["labels"], map_gt, m_prob)))
        flat = gather_to_host([c for *_, st in jobs for c in st["costs"]])
        off, mats, spans = 0, [], []
        for _, _, sampler, st in jobs:
            n = len(st["costs"])
            host = flat[off:off + n]; off += n
            m = sampler.cost_mats(st, host)
            spans.append((len(mats), len(mats) + len(m))); mats.extend(m)
        assigns = lsa_many(mats)
        arrs, aspans = [], []
        for (_, _, sampler, st), sp in zip(jobs, spans):
            a = sampler.index_arrays(st, assigns[sp[0]:sp[1]])
            aspans.append((len(arrs), len(arrs) + len(a))); arrs.extend(a)
        devs = to_device_async_many(arrs, det_gt["sid"].device) if arrs else []
        saved = getattr(dec.det_sampler, "indices", None)   # GT 손실(loss_det)이 쓴 값 보존 — build 가 덮어쓴다(부모와 같음)
        out = []
        for (task, l, sampler, st), sp, asp in zip(jobs, spans, aspans):
            dv = devs[asp[0]:asp[1]]
            tgt = sampler.build(st, assigns[sp[0]:sp[1]], dv)
            if task == "det":
                flat_rows, gidx = dv[2], dv[3]
            else:
                flat_rows, gidx = dv[0], dv[1]
            out.append((task, l, tgt, flat_rows, gidx))
        dec.det_sampler.indices = saved
        self._sm_last = (out, d_prob, m_prob)   # 기록 키 계산용(이번 순전파에서만 쓰고 지운다)
        return out

    # ------------------------------------------------------------------ 손실 = 부모 그대로 + 기록 키
    def _distill_losses(self, model_outs, t):
        out = super()._distill_losses(model_outs, t)
        jobs, d_prob, m_prob = self._sm_last
        self._sm_last = None
        det_out, map_out = model_outs[0], model_outs[1]
        for task, l, _, rows, gidx in jobs:
            src, prob = (det_out, d_prob) if task == "det" else (map_out, m_prob)
            if l != len(src["classification"]) - 1:
                continue
            with torch.no_grad():
                sp = src["classification"][l].flatten(0, 1)[rows].float().sigmoid().max(-1).values
                conf = sp > 0.5
                junk = prob[gidx].max(-1).values < 0.1
                out[f"distill_t_{task}_conf_junk_frac"] = (conf & junk).float().sum() / conf.float().sum().clamp(min=1.0)
        for k in ("distill_t_det_conf_junk_frac", "distill_t_map_conf_junk_frac"):
            if k not in out:
                raise RuntimeError(f"기록 키 {k} 가 계산되지 않았다(마지막 층 정합 없음 — distill_loss.layers 확인)")
        return out
