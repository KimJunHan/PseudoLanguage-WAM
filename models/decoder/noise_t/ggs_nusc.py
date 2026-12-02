# 신규(2026-12-01): GGS-N(nuScenes) 결선 — 설계 docs/ggs_planner_design_20261201.md §4.2, 준비 문서 docs/ggs_nusc_b2d_prep_20261201.md.
#   NAVSIM GGS 파일(ggs_teacher.py·ggs_decoder.py·ggs_loading.py — GGS-G1 관문이 GPU 에서 쓰는 중)은 고치지 않고 상속만 한다.
#   등록은 tools/ggs_nusc_register.py(GGS-N config 만 import) → 기존 config·NAVSIM GGS config 는 동작이 비트 동일.
#
#   [왜 필요한가 — 좌표계]
#   GGS 머리(teacher_gaussians, PlanGGSCond)는 'GGS 프레임' = x 전방·y 왼쪽, z = 지면 기준(NAVSIM ego 프레임)을 가정한다
#   (지도 Gaussian 을 x = 0/10/20 m 단면·y = ±횡거리·z = 0 에 놓음).
#   nuScenes 는 계획 프레임 = 라이다(LIDAR_TOP) 프레임 = x 오른쪽·y 전방·원점 라이다(지면 위 ≈ 1.84 m)이고 projection_mat 도 라이다 → 영상이다.
#   교사 기하 npz(tools/nuscenes/ggs/build_teacher_geom_nusc.py)는 이미 GGS 프레임(x_g = y_l, y_g = −x_l)으로 저장했고, 여기서는
#     (1) 후보 궤적(계획 프레임 m) → GGS 프레임: 같은 회전(원점·2D 이므로 높이 무관) — PlanMeanFlowHeadGGSNusc._denorm
#     (2) projection_mat(라이다 → 영상) → (GGS 프레임 → 영상): P_g = P_l · M, M: (x_g, y_g, z_g, 1) ↦ (−y_g, x_g, z_g − h_lidar, 1)
#         — SparseOneDecoderMeanFlowGGSNusc._ggs_context 가 GGS 경로(영상 표집·카메라 렌더 L_rec)에만 넘긴다. 디코더 본체는 원래 투영 그대로.
#     h_lidar = calib["lidar_height"](tools/nuscenes/ggs/calib_teacher_geom_nusc.py: info pkl lidar2ego z 중앙값). z_center 도 같은 지면 기준.
#   자차 상자 중심: nuScenes 계획 평가기(tools/eval_nusc_planning.single_coll)는 자차 상자를 궤적점(라이다 원점)에 중심으로 둔다 → ego_fwd = 0.
#   그 밖의 계산(교사 Gaussian·렌더·MeanFlow 손실·추론)은 부모와 같다. 로더는 NAVSIM 것을 그대로 쓴다(LoadTeacherGeomNavsim — 이름만 NAVSIM,
#   token 으로 npz 를 읽는 일반 로더; LoadTeacherDonorSlotsNavsim — LoadTeacherCacheNusc 상속, nuScenes 캐시에서 그대로 동작).
import torch
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
from mmdet.models import HEADS

from .ggs_decoder import SparseOneDecoderMeanFlowGGS
from .ggs_teacher import PlanMeanFlowHeadGGS

__all__ = ["PlanMeanFlowHeadGGSNusc", "SparseOneDecoderMeanFlowGGSNusc", "lidar_to_ggs_xy", "ggs_to_lidar_mat"]


def lidar_to_ggs_xy(xy):
    """(..., 2) 라이다 (x 오른쪽, y 전방) → GGS (x 전방, y 왼쪽)."""
    return torch.stack([xy[..., 1], -xy[..., 0]], -1)


def ggs_to_lidar_mat(lidar_height, device=None, dtype=torch.float32):
    """4×4 M: GGS 동차 좌표 (x_g, y_g, z_g, 1) → 라이다 (−y_g, x_g, z_g − h, 1)."""
    M = torch.zeros(4, 4, device=device, dtype=dtype)
    M[0, 1] = -1.0
    M[1, 0] = 1.0
    M[2, 2] = 1.0
    M[2, 3] = -float(lidar_height)
    M[3, 3] = 1.0
    return M


@PLUGIN_LAYERS.register_module()
class PlanMeanFlowHeadGGSNusc(PlanMeanFlowHeadGGS):
    """PlanMeanFlowHeadGGS + nuScenes 계획 프레임(라이다) → GGS 프레임 회전. ego_fwd 기본 0(평가기 자차 상자 중심 = 궤적점)."""

    def __init__(self, *args, ego_fwd=0.0, **kwargs):
        super().__init__(*args, ego_fwd=ego_fwd, **kwargs)
        if self.ggs_enable and "lidar_height" not in self.calib:
            raise ValueError("GGS-N: calib 에 lidar_height 가 없다(tools/nuscenes/ggs/calib_teacher_geom_nusc.py 산출 필요)")

    def _denorm(self, zn):
        return lidar_to_ggs_xy(super()._denorm(zn))


@HEADS.register_module()
class SparseOneDecoderMeanFlowGGSNusc(SparseOneDecoderMeanFlowGGS):
    """SparseOneDecoderMeanFlowGGS + GGS 경로용 투영 행렬 변환(라이다 → GGS 프레임). plan_meanflow = PlanMeanFlowHeadGGSNusc 필수."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.plan_meanflow, PlanMeanFlowHeadGGSNusc):
            raise ValueError("SparseOneDecoderMeanFlowGGSNusc 는 plan_meanflow=PlanMeanFlowHeadGGSNusc 가 필요")

    def _ggs_context(self, feature_maps, metas):
        proj = metas.get("projection_mat")
        if proj is None:
            raise RuntimeError("GGS-N: metas 에 projection_mat 이 없다")
        proj = torch.as_tensor(proj).float()
        M = ggs_to_lidar_mat(self.plan_meanflow.calib["lidar_height"], device=proj.device)
        m2 = dict(metas)
        m2["projection_mat"] = proj @ M
        return super()._ggs_context(feature_maps, m2)
