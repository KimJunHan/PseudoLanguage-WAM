# 수정(2026-10-15): 경로 이동 models/map/match_cost.py → models/head/online_map/match_cost.py (소스 정리, 동작 동일).
import torch
from mmdet.core.bbox.match_costs.builder import MATCH_COST
from mmdet.core.bbox.match_costs import build_match_cost
from torch.nn.functional import smooth_l1_loss


@MATCH_COST.register_module()
class LinesL1Cost(object):
    """LinesL1Cost.
     Args:
         weight (int | float, optional): loss_weight
    """

    def __init__(self, weight=1.0, beta=0.0, permute=False):
        self.weight = weight
        self.permute = permute
        self.beta = beta

    def __call__(self, lines_pred, gt_lines, **kwargs):
        """
        Args:
            lines_pred (Tensor): predicted normalized lines:
                [num_query, 2*num_points]
            gt_lines (Tensor): Ground truth lines
                [num_gt, 2*num_points] or [num_gt, num_permute, 2*num_points]
        Returns:
            torch.Tensor: reg_cost value with weight
                shape [num_pred, num_gt]
        """        
        if self.permute:
            assert len(gt_lines.shape) == 3
        else:
            assert len(gt_lines.shape) == 2

        num_pred, num_gt = len(lines_pred), len(gt_lines)
        if self.permute:
            # permute-invarint labels
            gt_lines = gt_lines.flatten(0, 1) # (num_gt*num_permute, 2*num_pts)

        num_pts = lines_pred.shape[-1]//2

        if self.beta > 0:
            lines_pred = lines_pred.unsqueeze(1).repeat(1, len(gt_lines), 1)
            gt_lines = gt_lines.unsqueeze(0).repeat(num_pred, 1, 1)
            dist_mat = smooth_l1_loss(lines_pred, gt_lines, reduction='none', beta=self.beta).sum(-1)
        
        else:
            dist_mat = torch.cdist(lines_pred, gt_lines, p=1)

        dist_mat = dist_mat / num_pts

        if self.permute:
            # dist_mat: (num_pred, num_gt*num_permute)
            dist_mat = dist_mat.view(num_pred, num_gt, -1) # (num_pred, num_gt, num_permute)
            dist_mat, gt_permute_index = torch.min(dist_mat, 2)
            return dist_mat * self.weight, gt_permute_index
        
        return dist_mat * self.weight


@MATCH_COST.register_module()
class MapQueriesCost(object):

    def __init__(self, cls_cost, reg_cost, iou_cost=None):

        self.cls_cost = build_match_cost(cls_cost)
        self.reg_cost = build_match_cost(reg_cost)

        self.iou_cost = None
        if iou_cost is not None:
            self.iou_cost = build_match_cost(iou_cost)

    # 수정(2026-11-10): 학습 속도 — 표본별 __call__(프로파일 59 ms/iter, LinesL1Cost.__call__ 35 ms/iter: 표본 32 × 층 6 번 반복,
    #   매번 커널 약 20 개 발사)을 표본·GT 를 이어 붙인 한 번의 계산으로 대신하는 packed(). __call__ 은 그대로 둔다(다른 호출부·종전 경로).
    #   지원 범위: cls_cost = mmdet FocalLossCost(binary_input=False), reg_cost = LinesL1Cost(permute=True, beta>0), iou_cost 없음,
    #   마스크 없음, ignore_cls_cost=False. 그 밖의 설정은 packed_supported() 가 False → 호출부가 종전 표본별 경로를 쓴다.
    PACKED_GT_CHUNK = 256  # 수정(2026-11-10): smooth-L1 중간 텐서(GT 행 × Q × P × 40 float32) 상한 ≈ 156 MB 가 되도록 GT 행을 나눔(행마다 독립 계산이라 값 동일)

    def packed_supported(self):
        """# 수정(2026-11-10): packed() 가 __call__ 과 같은 식을 재현할 수 있는 설정인지."""
        from mmdet.core.bbox.match_costs.match_cost import FocalLossCost
        return (type(self.cls_cost) is FocalLossCost and not self.cls_cost.binary_input
                and type(self.reg_cost) is LinesL1Cost and self.reg_cost.permute and self.reg_cost.beta > 0
                and self.iou_cost is None)

    def packed(self, scores, lines, gt_labels, gt_lines, gt_sid):
        """# 수정(2026-11-10): 표본 전체에 대한 비용을 한 번에 계산한다.
        scores (bs, Q, C) 로짓, lines (bs, Q, D) 정규화 예측, gt_labels (N,), gt_lines (N, P, D) 정규화 GT, gt_sid (N,) GT 별 표본 번호.
        반환 cost (N, Q), gt_permute_idx (N, Q). 행 j(표본 s 의 k 번째 GT)의 전치가 종전 __call__(표본 s) 의 열 k 와 비트까지 같다:
        - FocalLossCost: sigmoid·log·pow·곱은 원소별 식(mmdet _focal_loss_cost 와 같은 식·같은 연산 순서)이라 배치 전체에서 계산해도 같고,
          [표본, :, 라벨] 고르기는 복사, 뺄셈·weight 곱은 원소별.
        - LinesL1Cost(beta>0): 종전 repeat 로 만든 (Q, G·P, D) 쌍과 같은 (예측, GT 순열) 쌍을 expand 로 (n, Q, P, D) 에 놓고 같은
          smooth_l1_loss(원소별) → 마지막 축 D 합 → / num_pts → 순열 축 min → × weight. 합·min 은 마지막 축 축소로, 출력 개수와 무관하게
          같은 축소 순서(H200 실측: 합·min 값·min 인덱스 비트 동일, 동률 포함 — docs/match_speed_20261110.md).
        - cls + reg, nan_to_num 은 원소별."""
        cc = self.cls_cost
        p = scores.sigmoid()
        neg_cost = -(1 - p + cc.eps).log() * (
            1 - cc.alpha) * p.pow(cc.gamma)
        pos_cost = -(p + cc.eps).log() * cc.alpha * (
            1 - p).pow(cc.gamma)
        cls_cost = (pos_cost[gt_sid, :, gt_labels] - neg_cost[gt_sid, :, gt_labels]) * cc.weight  # (N, Q)

        rc = self.reg_cost
        n_gt, num_q = gt_lines.shape[0], lines.shape[1]
        num_pts = lines.shape[-1] // 2
        num_perm, dim = gt_lines.shape[1], gt_lines.shape[2]
        reg_cost = lines.new_empty((n_gt, num_q))
        gt_permute_idx = torch.empty((n_gt, num_q), dtype=torch.long, device=lines.device)
        for s in range(0, n_gt, self.PACKED_GT_CHUNK):
            e = min(s + self.PACKED_GT_CHUNK, n_gt)
            pred = lines[gt_sid[s:e]][:, :, None, :].expand(e - s, num_q, num_perm, dim)
            gt = gt_lines[s:e][:, None, :, :].expand(e - s, num_q, num_perm, dim)
            dist_mat = smooth_l1_loss(pred, gt, reduction='none', beta=rc.beta).sum(-1)
            dist_mat = dist_mat / num_pts
            dist_mat, perm = torch.min(dist_mat, 2)
            reg_cost[s:e] = dist_mat * rc.weight
            gt_permute_idx[s:e] = perm

        cost = cls_cost + reg_cost
        cost = torch.nan_to_num(cost)
        return cost, gt_permute_idx

    def __call__(self, preds: dict, gts: dict, ignore_cls_cost: bool):

        # classification and bboxcost.
        cls_cost = self.cls_cost(preds['scores'], gts['labels'])

        # regression cost
        regkwargs = {}
        if 'masks' in preds and 'masks' in gts:
            assert isinstance(self.reg_cost, DynamicLinesCost), ' Issues!!'
            regkwargs = {
                'masks_pred': preds['masks'],
                'masks_gt': gts['masks'],
            }

        reg_cost = self.reg_cost(preds['lines'], gts['lines'], **regkwargs)
        if self.reg_cost.permute:
            reg_cost, gt_permute_idx = reg_cost

        # weighted sum of above three costs
        if ignore_cls_cost:
            cost = reg_cost
        else:
            cost = cls_cost + reg_cost

        # Iou
        if self.iou_cost is not None:
            iou_cost = self.iou_cost(preds['lines'],gts['lines'])
            cost += iou_cost

        cost = torch.nan_to_num(cost)

        if self.reg_cost.permute:
            return cost, gt_permute_idx
        return cost
