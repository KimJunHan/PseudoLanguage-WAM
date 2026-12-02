# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 평가 지표(실제 센서 대비).
#   입력은 정답과 같은 7 채널 (B, 7, H, W) 예측(점유 = 확률)과 정답(targets.TARGET_CHANNELS). 누적 합만 들고 다니다 끝에 비율을 낸다.
#   지표:
#     IoU(임계 0.5): lidar_any, lidar_obj, radar_occ.
#     AUROC(칸 전체 모음, 확률 1,000 구간 히스토그램): 같은 세 채널 — 임계와 무관한 순위 지표(교사 토큰 3D 탐침과 같은 기준).
#     높이 MAE [m]: 정답 lidar_any 칸에서 zmax·zmean 각각.
#     레이더 속도: 정답 radar_occ 칸에서 2D 끝점 오차(EPE, m/s)와 시선(radial) 속도 MAE(칸 중심 방향 단위벡터와의 내적).
#     첫 물체 거리(BEV "깊이"): 방위 bins 개(기본 72, 5°)마다 lidar_obj 점유 칸 중 자차(원점)에서 가장 가까운 칸 중심 거리.
#       둘 다 물체가 있는 방위에서의 거리 MAE [m] + 물체 유무 일치율.
import math

import torch

__all__ = ["PseudoSensorMetric"]


class PseudoSensorMetric:
    def __init__(self, cell_centers_metric, thr=0.5, az_bins=72):
        c = cell_centers_metric.double().cpu()                     # (L, 2) [m]
        self.r = c.norm(dim=-1)
        self.rhat = c / self.r.clamp(min=1e-6)[:, None]
        az = torch.atan2(c[:, 1], c[:, 0])
        self.az_bin = ((az + math.pi) / (2 * math.pi) * az_bins).long().clamp(0, az_bins - 1)
        self.az_bins, self.thr = az_bins, float(thr)
        self.s = {}
        self.nb = 1000
        self.hist = {k: torch.zeros(2, self.nb, dtype=torch.float64) for k in ("lidar_any", "lidar_obj", "radar_occ")}

    def _auroc(self, name):
        neg, pos = self.hist[name]
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0:
            return float("nan")
        # 높은 점수부터 누적: AUROC = P(점수_양 > 점수_음) + 0.5·P(같은 구간)
        neg_below = torch.cumsum(neg, 0) - neg
        return float(((pos * (neg_below + 0.5 * neg)).sum()) / (P * N))

    def _add(self, k, v):
        self.s[k] = self.s.get(k, 0.0) + float(v)

    def _first_hit(self, occ):
        """occ (B, L) bool → (B, bins) 최소 거리(물체 없으면 inf)."""
        B = occ.shape[0]
        r = torch.where(occ, self.r[None].expand(B, -1), torch.full_like(self.r[None].expand(B, -1), float("inf")))
        out = torch.full((B, self.az_bins), float("inf"), dtype=torch.float64)
        return out.scatter_reduce(1, self.az_bin[None].expand(B, -1), r, reduce="amin", include_self=True)

    def update(self, pred, target):
        p = pred.detach().double().cpu().flatten(2)                 # (B, 7, L)
        t = target.detach().double().cpu().flatten(2)
        if p.shape != t.shape or p.shape[1] != 7:
            raise ValueError(f"PseudoSensorMetric: pred {tuple(p.shape)} target {tuple(t.shape)}")
        self._add("n", p.shape[0])
        for name, ch in (("lidar_any", 0), ("lidar_obj", 1), ("radar_occ", 4)):
            pb, tb = p[:, ch] >= self.thr, t[:, ch] > 0.5
            self._add(f"{name}_inter", (pb & tb).sum())
            self._add(f"{name}_union", (pb | tb).sum())
            b = (p[:, ch].clamp(0, 1) * self.nb).long().clamp(max=self.nb - 1).flatten()
            lab = tb.flatten().long()
            self.hist[name].index_put_((lab, b), torch.ones_like(b, dtype=torch.float64), accumulate=True)
        m = t[:, 0] > 0.5
        self._add("h_n", m.sum())
        self._add("zmax_abs", ((p[:, 2] - t[:, 2]).abs() * m).sum())
        self._add("zmean_abs", ((p[:, 3] - t[:, 3]).abs() * m).sum())
        m = t[:, 4] > 0.5
        dv = p[:, 5:7] - t[:, 5:7]
        self._add("v_n", m.sum())
        self._add("v_epe", (dv.norm(dim=1) * m).sum())
        vr_p = (p[:, 5:7] * self.rhat.T[None]).sum(1)
        vr_t = (t[:, 5:7] * self.rhat.T[None]).sum(1)
        self._add("vr_abs", ((vr_p - vr_t).abs() * m).sum())
        fp, ft = self._first_hit(p[:, 1] >= self.thr), self._first_hit(t[:, 1] > 0.5)
        both = torch.isfinite(fp) & torch.isfinite(ft)
        self._add("fh_n", both.sum())
        self._add("fh_abs", torch.where(both, (fp - ft).abs(), torch.zeros_like(fp)).sum())
        self._add("fh_agree", (torch.isfinite(fp) == torch.isfinite(ft)).sum())
        self._add("fh_total", fp.numel())

    def compute(self):
        s, d = self.s, lambda a, b: (s.get(a, 0.0) / s[b]) if s.get(b, 0.0) > 0 else float("nan")
        return {
            "num_samples": int(s.get("n", 0)),
            "iou_lidar_any": d("lidar_any_inter", "lidar_any_union"),
            "iou_lidar_obj": d("lidar_obj_inter", "lidar_obj_union"),
            "iou_radar_occ": d("radar_occ_inter", "radar_occ_union"),
            "auroc_lidar_any": self._auroc("lidar_any"),
            "auroc_lidar_obj": self._auroc("lidar_obj"),
            "auroc_radar_occ": self._auroc("radar_occ"),
            "mae_lidar_zmax_m": d("zmax_abs", "h_n"),
            "mae_lidar_zmean_m": d("zmean_abs", "h_n"),
            "epe_radar_vel_mps": d("v_epe", "v_n"),
            "mae_radar_radial_vel_mps": d("vr_abs", "v_n"),
            "mae_first_hit_range_m": d("fh_abs", "fh_n"),
            "first_hit_presence_agree": d("fh_agree", "fh_total"),
        }
