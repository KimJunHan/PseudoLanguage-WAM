# 수정(2026-12-03): 새 파일 — B2D 개선 L1(옆 후보 공급)용 계획 디코더(docs/b2d_improve_prereg_20261203.md §3.2).
#   SparsePlanDecoderS1 과 출력이 비트 동일하다(속도 재채점 판정은 S1 그대로). 다른 점은 두 가지뿐이다:
#   SparsePlanDecoderFixTrace = 기준 갈래용(RescoreFix 와 출력 동일, 계측만).
#   (1) rescore_speed 가 재채점 입력(검출 앵커·확신도·클래스·운동 예측)을 self._scene 에 남긴다(값 복사, 출력 무영향).
#   (2) 에이전트가 부르는 보조 함수: path_t_first(후보 경로들의 S1 과 같은 상자 충돌 첫 시점), objects()(검출 물체 목록).
#   그래서 L1 에이전트의 옆 후보 위험 판정은 배포 재채점과 같은 상자·문턱·오프셋·운동 모드·'others' 제외를 쓴다.
import importlib

import torch
from mmdet.core.bbox.builder import BBOX_CODERS

_s1 = importlib.import_module("tools.b2d_improve.b2d_s1_register_20261203")
_rf = importlib.import_module("tools.b2d_rescore_fix_register_20261130")
X, Y, W, L, SIN_YAW, COS_YAW = _rf.X, _rf.Y, _rf.W, _rf.L, _rf.SIN_YAW, _rf.COS_YAW


class _SceneCacheMixin:
    """재채점 입력 보관 + 보조 함수. 출력은 바꾸지 않는다(값 복사만)."""
    _scene = None

    def rescore_speed(self, speed_dict, det_output, motion_output):
        det_cls = det_output["classification"][-1].sigmoid()
        self._scene = dict(det_anchors=det_output["prediction"][-1].detach().clone(),
                           det_conf=det_cls.max(dim=-1).values.detach().clone(),
                           labels=det_cls.argmax(dim=-1).detach().clone(),
                           motion_cls=motion_output["classification"][-1].sigmoid().detach().clone(),
                           motion_reg=motion_output["prediction"][-1].cumsum(-2).detach().clone())
        return super().rescore_speed(speed_dict, det_output, motion_output)

    @torch.no_grad()
    def path_t_first(self, paths):
        """paths (K, T, 2) 라이다 좌표 누적 궤적(2 Hz, T ≤ 6). 반환 (K,) 첫 충돌 시점 색인, 충돌 없으면 T. 재채점과 같은 판정."""
        s = self._scene
        if s is None:
            raise RuntimeError("path_t_first: 이번 틱 재채점 입력이 없다")
        p = torch.as_tensor(paths, dtype=s["det_anchors"].dtype, device=s["det_anchors"].device)[None]
        K, T = p.shape[1], p.shape[2]
        col, _ = self._collisions(p, s["motion_cls"], s["motion_reg"], s["det_anchors"], s["det_conf"], s["labels"], T, K)
        per_t = col.any(dim=2).any(dim=2)[0]                     # (K, T)
        idx = torch.arange(T, device=per_t.device).expand_as(per_t)
        return torch.where(per_t, idx, torch.full_like(idx, T)).min(dim=1).values.cpu().numpy()

    @torch.no_grad()
    def objects(self, conf_thr=0.15):
        """검출 물체(확신도 ≥ conf_thr, 'others' 등 exclude_classes 제외) 목록: x, y, w, l, yaw, label, conf, top-1 운동 3 s 변위(dx, dy)."""
        s = self._scene
        if s is None:
            return []
        a = s["det_anchors"][0]; c = s["det_conf"][0]; lab = s["labels"][0]
        mi = s["motion_cls"][0].argmax(-1)
        mreg = s["motion_reg"][0][torch.arange(a.shape[0], device=a.device), mi]   # (A, Tm, 2) 누적
        keep = c >= conf_thr
        for ex in self.exclude_classes:
            keep &= lab != ex
        out = []
        for i in torch.nonzero(keep).flatten().tolist():
            wl = a[i, [W, L]].clamp(max=5.0).exp()
            d = mreg[i, min(5, mreg.shape[1] - 1)]
            out.append(dict(x=float(a[i, X]), y=float(a[i, Y]), w=float(wl[0]), l=float(wl[1]),
                            yaw=float(torch.atan2(a[i, SIN_YAW], a[i, COS_YAW])), label=int(lab[i]), conf=float(c[i]),
                            dx=float(d[0]), dy=float(d[1])))
        return out


@BBOX_CODERS.register_module()
class SparsePlanDecoderS1L1(_SceneCacheMixin, _s1.SparsePlanDecoderS1):
    """S1 과 출력 비트 동일 + 재채점 입력 보관(L1 에이전트용)."""


@BBOX_CODERS.register_module()
class SparsePlanDecoderFixTrace(_SceneCacheMixin, _rf.SparsePlanDecoderRescoreFix):
    """RescoreFix(기준 갈래)와 출력 비트 동일 + 재채점 입력 보관(계측 objects 기록용). L1 은 쓰지 않는다."""
