# 수정(2026-10-15): 경로 이동 models/det/target.py → models/head/detection_tracking/target.py. Sparse4DHead 전용 DN 메서드
#   (get_dn_anchors / update_dn / cache_dn) 제거 — 헝가리안 정합(sample) 동작 동일.
import torch
from ...common.sync_free import const_like, to_device_async, gather_to_host, to_device_async_many, lsa_many, pack_index, block_transpose  # 수정(2026-11-10): 정합 일괄 H2D·스레드 정합·표본별 전치 배치 도우미 추가. 수정(2026-11-09): gather_to_host 추가(정합 비용 일괄 전송). 수정(2026-10-10): 동기화 제거(속도) — 값 동일, models/common/sync_free.py 참조
import numpy as np
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from mmdet.core.bbox.builder import BBOX_SAMPLERS

from ...common.box3d import *
from ...common.base_target import BaseTargetWithDenoising


__all__ = ["SparseBox3DTarget"]


@BBOX_SAMPLERS.register_module()
class SparseBox3DTarget(BaseTargetWithDenoising):
    def __init__(
        self,
        cls_weight=2.0,
        alpha=0.25,
        gamma=2,
        eps=1e-12,
        box_weight=0.25,
        reg_weights=None,
        cls_wise_reg_weights=None,
        num_dn_groups=0,
        dn_noise_scale=0.5,
        max_dn_gt=32,
        add_neg_dn=True,
        num_temp_dn_groups=0,
    ):
        super(SparseBox3DTarget, self).__init__(
            num_dn_groups, num_temp_dn_groups
        )
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.reg_weights = reg_weights
        if self.reg_weights is None:
            self.reg_weights = [1.0] * 8 + [0.0] * 2
        self.cls_wise_reg_weights = cls_wise_reg_weights
        # 수정(2026-10-15): dn_noise_scale / max_dn_gt / add_neg_dn 은 DN 경로 제거로 쓰이지 않는다(config 호환용으로만 받음).

    def encode_reg_target(self, box_target, device=None):
        outputs = []
        for box in box_target:
            output = torch.cat(
                [
                    box[..., X:Z + 1],  # 수정(2026-10-10): 리스트 인덱스→슬라이스(같은 값, H2D 동기화 제거)
                    box[..., W:H + 1].log(),
                    torch.sin(box[..., YAW]).unsqueeze(-1),
                    torch.cos(box[..., YAW]).unsqueeze(-1),
                    box[..., YAW + 1 :],
                ],
                dim=-1,
            )
            if device is not None:
                output = output.to(device=device)
            outputs.append(output)
        return outputs

    def sample(
        self,
        cls_pred,
        box_pred,
        cls_target,
        box_target,
    ):
        # 수정(2026-11-09): 학습 속도 — 비용 계산(prepare)과 정합·목표 생성(finish)을 둘로 나눴다. 이 함수의 동작·결과는 종전과 같다
        #   (prepare → 이 층 비용만 GPU→CPU 1 회 → finish). unified_decoder.loss 는 det·map 전 층의 prepare 를 먼저 부르고
        #   비용을 한 번에 옮긴 뒤(gather_to_host) 층별 finish 를 부른다 → 층마다 있던 GPU→CPU 대기 6 회가 1 회로 준다.
        st = self.prepare(cls_pred, box_pred, cls_target, box_target)
        return self.finish(st, gather_to_host(st["costs"]))

    def pack_gt(self, cls_target, box_target, device):
        """# 수정(2026-11-10): 학습 속도 — GT 를 표본 순서대로 한 텐서(N = 표본별 GT 수 합)로 이어 붙이고, 종전 prepare 가 표본마다
        (그리고 층마다 6 번) 하던 encode_reg_target · instance_reg_weights 계산을 이어 붙인 텐서에서 한 번만 한다.
        모두 원소별 연산(slice·log·sin·cos·isnan·where)이라 표본별로 계산한 값과 비트까지 같다(GT 는 층과 무관해 층 간 공유해도 같음).
        표본 길이는 텐서 모양에서 읽으므로 동기화가 없다."""
        pk = pack_index([len(t) for t in cls_target], device)  # 수정(2026-11-10): 표본 번호 등 보조 인덱스(H2D 1 회)
        labels = torch.cat([t.to(device=device) for t in cls_target])
        box = torch.cat([b.to(device=device) for b in box_target])
        box = torch.cat(
            [
                box[..., X:Z + 1],
                box[..., W:H + 1].log(),
                torch.sin(box[..., YAW]).unsqueeze(-1),
                torch.cos(box[..., YAW]).unsqueeze(-1),
                box[..., YAW + 1 :],
            ],
            dim=-1,
        )  # 수정(2026-11-10): encode_reg_target 와 같은 식(이어 붙인 GT 에 한 번)
        weights = torch.logical_not(box.isnan()).to(dtype=box.dtype)
        if self.cls_wise_reg_weights is not None:
            for cls, weight in self.cls_wise_reg_weights.items():
                weights = torch.where(
                    (labels == cls)[:, None],
                    const_like(weights, weight),
                    weights,
                )  # 수정(2026-11-10): 종전 표본별 instance_reg_weights 와 같은 식(이어 붙인 GT 에 한 번)
        pk.update(labels=labels, box=box, weights=weights)
        return pk

    def prepare(self, cls_pred, box_pred, cls_target, box_target, gt=None):
        """# 수정(2026-11-09): 종전 sample() 의 비용 계산 부분. 반환 st["costs"] = 비용 텐서 목록(GPU, detach).
        # 수정(2026-11-10): 학습 속도 — 표본 32 개 파이썬 반복(표본마다 커널 약 30 개 발사, 프로파일 _cls_cost 61 + _box_cost 21 +
        #   encode_reg_target 19 ms/iter)을 이어 붙인 GT 에 대한 한 번의 계산으로 바꿨다. 비용 (N, num_pred) 의
        #   행 offs[i]:offs[i+1] 의 전치가 종전 표본 i 의 비용 (num_pred, G_i) 와 비트까지 같다:
        #   neg/pos 는 원소별 식이라 전체 배치에서 계산해도 같고, 열 고르기(gather)·뺄셈·곱은 원소별,
        #   box 비용의 마지막 축(10) 합은 출력 개수와 무관하게 같은 축소 순서(H200 실측 비트 동일, docs/match_speed_20261110.md).
        #   종전 finish 의 np.where(-inf·NaN → 1e8) 를 GPU 의 같은 원소별 치환으로 옮겼다(1e8 은 float32 로 정확히 표현, 결과 float32 동일).
        #   그 뒤 block_transpose 로 표본별 (num_pred, G_i) 전치 블록을 이어 붙여 보낸다 → 호스트에서 복사 없이 종전과 같은 C 연속 행렬.
        #   gt: pack_gt 결과(층 간 공유). None 이면 여기서 만든다."""
        bs, num_pred, num_cls = cls_pred.shape
        if gt is None:
            gt = self.pack_gt(cls_target, box_target, box_pred.device)
        sid, labels = gt["sid"], gt["labels"]

        cls_sig = cls_pred.sigmoid()
        neg_cost = (
            -(1 - cls_sig + self.eps).log()
            * (1 - self.alpha)
            * cls_sig.pow(self.gamma)
        )
        pos_cost = (
            -(cls_sig + self.eps).log()
            * self.alpha
            * (1 - cls_sig).pow(self.gamma)
        )  # 수정(2026-11-10): _cls_cost 와 같은 식을 배치 전체에 한 번
        cls_cost = (pos_cost[sid, :, labels] - neg_cost[sid, :, labels]) * self.cls_weight  # (N, num_pred)

        box_cost = (
            torch.sum(
                torch.abs(box_pred[sid] - gt["box"][:, None])
                * gt["weights"][:, None]
                * const_like(box_pred, self.reg_weights),
                dim=-1,
            )
            * self.box_weight
        )  # 수정(2026-11-10): _box_cost 와 같은 식·같은 곱 순서, (N, num_pred)

        cost = (cls_cost + box_cost).detach()
        cost = torch.where(torch.isneginf(cost) | torch.isnan(cost), const_like(cost, 1e8), cost)
        costs = [block_transpose(cost, gt)]
        return dict(costs=costs, cls_pred=cls_pred, box_pred=box_pred, cls_target=cls_target, gt=gt)

    def cost_mats(self, st, host_costs):
        """# 수정(2026-11-10): host_costs[0](block_transpose 결과)에서 표본별 정합 입력 (num_pred, G_i) C 연속 float32 뷰를 꺼낸다(GT 0 개 → None).
        값은 종전 finish 의 np.where 결과와 같다(치환은 prepare 에서 GPU 로 같은 식)."""
        gt = st["gt"]
        flat = host_costs[0]
        num_pred = st["cls_pred"].shape[1]
        offs = gt["offs"]
        return [None if g == 0 else flat[offs[i] * num_pred:offs[i + 1] * num_pred].reshape(num_pred, g)
                for i, g in enumerate(gt["lens"])]

    def index_arrays(self, st, assigns):
        """# 수정(2026-11-10): 표본별 정합 (pred_idx, target_idx) 를 한 번에 올릴 CPU 정수 배열로 만든다.
        반환 [pred_idx 들 이어 붙임, target_idx 들, 평탄 행 번호 b*num_pred+pred_idx, 이어 붙인 GT 번호 offs[b]+target_idx]."""
        gt = st["gt"]
        num_pred = st["cls_pred"].shape[1]
        rows, cols, flat_rows, gidx = [], [], [], []
        for i, a in enumerate(assigns):
            if a is None:
                continue
            r, c = np.asarray(a[0], dtype=np.int64), np.asarray(a[1], dtype=np.int64)
            rows.append(r); cols.append(c)
            flat_rows.append(r + i * num_pred); gidx.append(c + gt["offs"][i])
        cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64)
        return [cat(rows), cat(cols), cat(flat_rows), cat(gidx)]

    def build(self, st, assigns, dev):
        """# 수정(2026-11-10): 종전 finish 의 목표 생성. 표본마다 index_put 3 회(32 × 3 회 발사)를 이어 붙인 정합 1 번 씩으로 바꿨다.
        (표본, pred) 쌍은 일대일 정합이라 겹치지 않으므로, 각 원소에 쓰이는 값(같은 GT 의 라벨·부호화 상자·가중치)이 종전과 같다.
        self.indices 는 종전처럼 표본별 [pred_idx, target_idx](장치 int64) 또는 [None, None] — 한 버퍼의 연속 조각 뷰(값 동일)."""
        cls_pred, box_pred, cls_target, gt = st["cls_pred"], st["box_pred"], st["cls_target"], st["gt"]
        bs, num_pred, num_cls = cls_pred.shape
        rows, cols, flat_rows, gidx = dev
        indices, off = [], 0
        for a in assigns:
            if a is None:
                indices.append([None, None]); continue
            n = len(a[0])
            indices.append([rows[off:off + n], cols[off:off + n]]); off += n

        output_cls_target = (
            cls_target[0].new_ones([bs, num_pred], dtype=torch.long) * num_cls
        )
        output_box_target = box_pred.new_zeros(box_pred.shape)
        output_reg_weights = box_pred.new_zeros(box_pred.shape)
        if len(flat_rows) > 0:
            output_cls_target.view(-1)[flat_rows] = gt["labels"][gidx]
            output_box_target.view(bs * num_pred, -1)[flat_rows] = gt["box"][gidx]
            output_reg_weights.view(bs * num_pred, -1)[flat_rows] = gt["weights"][gidx]
        self.indices = indices
        return output_cls_target, output_box_target, output_reg_weights

    def finish(self, st, host_costs):
        """# 수정(2026-11-09): 종전 sample() 의 정합·목표 생성 부분. host_costs = st["costs"] 의 CPU numpy(같은 순서).
        # 수정(2026-11-10): cost_mats → lsa_many(스레드 병렬 정합) → index_arrays → H2D 1 회 → build 로 나눴다(값 동일).
        #   unified_decoder._batched_assign 은 이 단계들을 det·map 전 층에 걸쳐 묶어 부른다."""
        assigns = lsa_many(self.cost_mats(st, host_costs))
        arrs = self.index_arrays(st, assigns)
        return self.build(st, assigns, to_device_async_many(arrs, st["box_pred"].device))

    def _cls_cost(self, cls_pred, cls_target):
        bs = cls_pred.shape[0]
        cls_pred = cls_pred.sigmoid()
        cost = []
        for i in range(bs):
            if len(cls_target[i]) > 0:
                neg_cost = (
                    -(1 - cls_pred[i] + self.eps).log()
                    * (1 - self.alpha)
                    * cls_pred[i].pow(self.gamma)
                )
                pos_cost = (
                    -(cls_pred[i] + self.eps).log()
                    * self.alpha
                    * (1 - cls_pred[i]).pow(self.gamma)
                )
                cost.append(
                    (pos_cost[:, cls_target[i]] - neg_cost[:, cls_target[i]])
                    * self.cls_weight
                )
            else:
                cost.append(None)
        return cost

    def _box_cost(self, box_pred, box_target, instance_reg_weights):
        bs = box_pred.shape[0]
        cost = []
        for i in range(bs):
            if len(box_target[i]) > 0:
                cost.append(
                    torch.sum(
                        torch.abs(box_pred[i, :, None] - box_target[i][None])
                        * instance_reg_weights[i][None]
                        * const_like(box_pred, self.reg_weights),  # 수정(2026-10-10): 장치별 캐시 상수
                        dim=-1,
                    )
                    * self.box_weight
                )
            else:
                cost.append(None)
        return cost
