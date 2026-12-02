# 수정(2026-10-15): 경로 이동 models/plan/decoder.py → models/head/motion_planning/plan_decoder.py (소스 정리, 동작 동일).
# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)" — rescore_mode="splat"(기본 "box" = 종전 rescore, 비트 동일).
#   종전 rescore: 검출 확신도 ≥ 0.15 물체의 top-1 모션 모드 박스와 자차 박스(크기 ×1.1, 전방 0.5 m)가 어느 시점이든 겹치면(0/1)
#     그 계획 모드 logit 에 −999(모든 모드가 겹치면 억제 없음).
#   splat(rescore_splat): 같은 문턱(score_thresh 0.15)을 통과한 물체만, 모든 모션 모드 k·미래 시점 t 마다 Gaussian 을 펼친다
#     (models/common/gaussian_splat.py 식 (1)~(3)):
#       평균 μ_akt = 물체 중심 + 누적 모션 변위(종전과 같은 좌표), 박스 공분산 Σ_a = R(ψ_akt) diag(ℓ²/12, w²/12) Rᵀ (ψ = 종전 get_yaw 규칙),
#       자차 박스 공분산 Σ_e(종전 자차 박스 크기·yaw·0.5 m 오프셋 중심), 충돌 공분산 Σ_c = Minkowski(Σ_a, Σ_e) (trace 최소 외접),
#       위치 불확실성 Σ_u(t) = (σ_v · t·Δt)² I (등속 가정의 속도 오차 σ_v → 위치 표준편차가 시간에 비례, Δt = 앵커 주기 1/2 Hz = 0.5 s),
#       가중치 w_ak = c_a · p_ak (c_a = 검출 확신도, p_ak = 모션 모드 점수 정규화 σ_k / Σ_k σ_k) — "선택적": 믿을 확률만큼만 점유.
#     계획 모드 m 의 충돌 확률 P_mt = 1 − Π_a (1 − Σ_k w_ak g_akmt), g = sqrt(|Σ_c|/|Σ_c+Σ_u|) exp(−½ dᵀ(Σ_c+Σ_u)⁻¹d) (d = 자차 − 물체 중심),
#     P_m = max_t P_mt, 순위 점수 = log σ(logit_m) + λ · log(1 − P_m) (λ = 1 이면 log(모드 확률 × 무충돌 확률); 0/1 억제 대신 부드러운 벌점).
#     수정(2026-11-10): 검토 — 계획 분류는 sigmoid(focal) logit 이라 확률 σ(logit) 의 로그(logsigmoid)에 벌점을 더한다(#이전 logit + λ log(1−P)).
#     입력은 함수 안에서 float32 로 바꾼다. splat 모드에서 σ_v·λ 가 None 이면 생성 시점에 ValueError(조용한 기본값 없음).
#     모든 모드가 충돌해도 상대 순위가 남으므로 종전의 "전부 충돌이면 억제 없음" 예외는 필요 없다(all_col 은 모두 False 로 반환).
#   새 값 σ_v(splat_sigma_v, m/s)·λ(splat_penalty) 는 val 이 아닌 train 분할에서만 고른다: tools/select_splat_rescore.py
#     (기본값 없음 — None 이면 splat 모드에서 오류. 선택 결과를 --cfg-options 로 넘긴다). 속도 앵커(rescore_speed) 경로는 splat 미지원(오류).
import torch
import numpy as np
from typing import Optional
from mmdet.core.bbox.builder import BBOX_CODERS
from ...common.box3d import *
from ..detection_tracking.decoder import *
from ...common.box_ops import box3d_to_corners_gpu
from ...common.gaussian_splat import box_cov, traj_yaw, splat_collision_prob  # 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)"


def check_collision(boxes1, boxes2):
    '''
        A rough check for collision detection:
            check if any corner point of boxes1 is inside boxes2 and vice versa.

        boxes1: tensor with shape [N, 7], [x, y, z, w, l, h, yaw]
        boxes2: tensor with shape [N, 7]
    '''
    col_1 = corners_in_box(boxes1.clone(), boxes2.clone())
    col_2 = corners_in_box(boxes2.clone(), boxes1.clone())
    collision = torch.logical_or(col_1, col_2)

    return collision


def corners_in_box(boxes1, boxes2):
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return False

    boxes1_yaw = boxes1[:, 6].clone()
    boxes1_loc = boxes1[:, :3].clone()
    cos_yaw = torch.cos(-boxes1_yaw)
    sin_yaw = torch.sin(-boxes1_yaw)
    rot_mat_T = torch.stack(
        [
            torch.stack([cos_yaw, sin_yaw]),
            torch.stack([-sin_yaw, cos_yaw]),
        ]
    )
    # translate and rotate boxes
    boxes1[:, :3] = boxes1[:, :3] - boxes1_loc
    boxes1[:, :2] = torch.einsum('ij,jki->ik', boxes1[:, :2], rot_mat_T)
    boxes1[:, 6] = boxes1[:, 6] - boxes1_yaw

    boxes2[:, :3] = boxes2[:, :3] - boxes1_loc
    boxes2[:, :2] = torch.einsum('ij,jki->ik', boxes2[:, :2], rot_mat_T)
    boxes2[:, 6] = boxes2[:, 6] - boxes1_yaw

    corners_box2 = box3d_to_corners_gpu(boxes2)[:, [0, 3, 7, 4], :2]
    # corners_box2 = torch.from_numpy(corners_box2).to(boxes2.device)
    H = boxes1[:, [3]]
    W = boxes1[:, [4]]

    collision = torch.logical_and(
        torch.logical_and(corners_box2[..., 0] <= H / 2, corners_box2[..., 0] >= -H / 2),
        torch.logical_and(corners_box2[..., 1] <= W / 2, corners_box2[..., 1] >= -W / 2),
    )
    collision = collision.any(dim=-1)

    return collision


# 분석: (2026-12-01, 주석만 추가) 계획 후처리·최종 모드 선택(등록 이름 BBOX_CODERS 'SparsePlanDecoder', config 키
# 분석:   model.head.onedecoder_head.plan_decoder). 학위논문 §4.3.5 '추론 시 선택', §5.4.6 '헤드와 후처리', 재채점 §6.2 정의 def:splat.
# 분석: 흐름(decode → select): ① 명령 선택(gt_ego_fut_cmd argmax, ego_fut_cmd > 1 일 때) → ② (temp, 2hz) 묶음 재채점
# 분석:   (rescore_mode 'box' = HiP-AD/SparseDrive 충돌 −999 벌점, 'splat' = log σ(z) + λ log(1 − P_m)) → ③ anchor_refer 묶음 argmax 로 모드 선택
# 분석:   → ④ 같은 모드 번호를 모든 앵커 묶음에 적용. 속도 앵커(speed, B2D) 는 decode 의 rescore_speed(box 만) 경로.
# 분석: 데이터셋별 최종 설정: nuScenes 평가 = rescore_mode 'splat', splat_sigma_v 0.0, splat_penalty 1.0(--cfg-options, train 분할 선택값,
# 분석:   results/eval_prevfinal_m*_ema_det_sel/splat_rescore_trainsel/cfg_options.txt). NAVSIM·B2D = 기본 'box'
# 분석:   (NAVSIM 은 이 뒤에 모델 밖 후보 선택 파이프라인 — 안전 필터·EC·교체 판정기, tools/navsim/{ec_consistency,epdms90,epdms91}).
# 분석: 형상: decode 입력 planning_output['classification'][-1] (B, N_plan, num_group), ['prediction'][-1] (B, N_plan, num_group·T·2) 증분 →
# 분석:   cls_preds[g] (B, cmd, mode), reg_preds[g] (B, cmd, mode, T, 2) 누적(cumsum). 출력 dict 의 'plan_{temp|spat}_{...}' (T, 2) 궤적.
@BBOX_CODERS.register_module()
class SparsePlanDecoder(object):
    def __init__(
            self,
            ego_fut_ts=6,
            ego_fut_cmd=3,
            ego_fut_mode=3,
            ego_vehicle='nus',
            ego_size=None,  #수정(2026-10-09): NAVSIM — ego_vehicle='custom' 일 때 [l, w, h] 직접 지정
            anchor_types=None,
            anchor_refer=None,
            speed_refer=None,
            with_rescore=False,
            adapt_status=False,
            ego_start_yaw=None,  # 수정(2026-11-06): rescore 자차 박스 정지 모드·첫 시점 yaw(라디안). None=π/2(y 전진, nuScenes·B2D 종전값), NAVSIM(+x 전진)=0.0
            rescore_ego_offset=0.5,  # 수정(2026-11-06): rescore 자차 박스 중심의 궤적 원점 대비 전방 오프셋(m). 0.5=SparseDrive nuScenes 라이다 원점값, NAVSIM 후륜축 원점=1.461
            rescore_mode="box",  # 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)" — "box"(기본, 종전) | "splat"
            splat_sigma_v=None,  # 수정(2026-11-10): (가) 위치 불확실성 증가율(m/s). train 분할 선택값(tools/select_splat_rescore.py)
            splat_penalty=None,  # 수정(2026-11-10): (가) 벌점 세기 λ. train 분할 선택값
    ):
        super(SparsePlanDecoder, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_cmd = ego_fut_cmd
        self.ego_fut_mode = ego_fut_mode
        self.ego_vehicle = ego_vehicle
        self.with_rescore = with_rescore
        self.adapt_status = adapt_status
        self.ego_start_yaw = float(np.pi / 2 if ego_start_yaw is None else ego_start_yaw)  # 수정(2026-11-06): 전진축 규약(위 인자 설명)
        self.rescore_ego_offset = float(rescore_ego_offset)  # 수정(2026-11-06): 자차 박스 전방 오프셋(위 인자 설명)
        # 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)" — 파일 머리 설명. box 면 아래 값은 읽지 않는다.
        assert rescore_mode in ("box", "splat"), rescore_mode
        self.rescore_mode = rescore_mode
        self.splat_sigma_v = None if splat_sigma_v is None else float(splat_sigma_v)
        self.splat_penalty = None if splat_penalty is None else float(splat_penalty)
        if rescore_mode == "splat" and (self.splat_sigma_v is None or self.splat_penalty is None):  # 수정(2026-11-10): 검토 — 생성 시점 검사
            raise ValueError("rescore_mode='splat' 은 splat_sigma_v·splat_penalty 가 필요하다 — train 분할에서 tools/select_splat_rescore.py 로 "
                             "고른 값을 --cfg-options 로 넘길 것(val 로 고르지 않는다). 기록·덤프는 rescore_mode=box 로 실행")

        self.anchor_types = anchor_types
        self.anchor_refer = anchor_refer

        self.speed_refer = speed_refer

        assert anchor_types is not None
        self.num_group = len(anchor_types)

        if self.ego_vehicle == 'nus':
            self.ego_size = [4.08, 1.73, 1.56]
        elif self.ego_vehicle == 'b2d':
            self.ego_size = [4.89, 1.84, 1.49]
        elif self.ego_vehicle == 'custom':
            #수정(2026-10-09): NAVSIM 자차 제원(변환기 egometa 출력값)
            if ego_size is None or len(ego_size) != 3:
                raise ValueError("ego_vehicle='custom' 은 ego_size=[l, w, h] 가 필요하다.")
            self.ego_size = list(ego_size)
        else:
            raise NotImplementedError

    def decode(self, ego_output, det_output, motion_output, planning_output, data):

        prediction = planning_output['prediction'][-1]
        classification = planning_output['classification'][-1]

        reg_preds = list(prediction.chunk(chunks=self.num_group, dim=2))
        cls_preds = list(classification.chunk(chunks=self.num_group, dim=2))

        batch_size = classification.shape[0]
        for i in range(self.num_group):
            cls_preds[i] = cls_preds[i].reshape(batch_size, self.ego_fut_cmd, -1)
            reg_preds[i] = reg_preds[i].reshape(batch_size, self.ego_fut_cmd, -1, self.ego_fut_ts, 2).cumsum(dim=-2)

        cls_preds, reg_preds = self.select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)

        outputs = []
        for i in range(batch_size):
            output = dict()
            # 수정(2026-10-09): 계획 모드별 확률 시각화용 출력(평가 지표에는 쓰지 않음)
            _mreg, _mcls = self._vis_modes
            output["plan_modes"] = _mreg[i].cpu()                       # (모드, T, 2) 누적 궤적
            output["plan_mode_probs"] = _mcls[i].float().softmax(-1).cpu()  # (모드,)
            speed_dict = dict()
            for idx, anchor_type in enumerate(self.anchor_types):
                if anchor_type[0] in ["temp", "spat"]:
                    output["plan_{}_{}".format(anchor_type[0], anchor_type[1])] = reg_preds[idx][i].cpu()
                elif anchor_type[0] == "speed":
                    if anchor_type[1] not in speed_dict:
                        speed_dict[anchor_type[1]] = {
                            "cls_preds": [cls_preds[idx]],
                            "reg_preds": [reg_preds[idx][i]],
                            "speed_areas": [anchor_type[2]]
                        }
                    else:
                        speed_dict[anchor_type[1]]["cls_preds"].append(cls_preds[idx])
                        speed_dict[anchor_type[1]]["reg_preds"].append(reg_preds[idx][i])
                        speed_dict[anchor_type[1]]["speed_areas"].append(anchor_type[2])
                else:
                    raise NotImplementedError


            if len(speed_dict):
                for speed_type in speed_dict:
                    speed_dict[speed_type]["cls_preds"] = torch.stack(speed_dict[speed_type]["cls_preds"])
                    speed_dict[speed_type]["reg_preds"] = torch.stack(speed_dict[speed_type]["reg_preds"])

                if self.with_rescore and len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0:
                    speed_dict = self.rescore_speed(speed_dict, det_output, motion_output)

                for speed_type in speed_dict:
                    speed_cls_preds = speed_dict[speed_type]["cls_preds"]
                    speed_reg_preds = speed_dict[speed_type]["reg_preds"]

                    speed_idx = torch.argmax(speed_cls_preds)
                    if self.adapt_status:
                        status_idx = -1
                        ego_speed = ego_output['status'][-1][i, 0, 0].item()
                        for idx, (start, end) in enumerate(speed_dict[speed_type]["speed_areas"]):
                            if ego_speed >= start and ego_speed < end:
                                status_idx = idx
                        if status_idx != -1:
                            speed_idx = status_idx

                    output["plan_speed_{}".format(speed_type)] = speed_reg_preds[speed_idx].cpu()

            outputs.append(output)
        return outputs

    def select(self, ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        if len(det_output["prediction"]) > 0:
            det_classification = det_output["classification"][-1].sigmoid()
            det_anchors = det_output["prediction"][-1]
            det_confidence = det_classification.max(dim=-1).values

        if len(motion_output["prediction"]) > 0:
            motion_cls = motion_output["classification"][-1].sigmoid()
            motion_reg = motion_output["prediction"][-1].cumsum(-2)

        # cmd select
        bs, fut_cmd, fut_mode = cls_preds[0].shape
        bs_indices = torch.arange(bs, device=cls_preds[0].device)

        # step1. select command
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1) if fut_cmd > 1 else 0
        for i in range(self.num_group):
            cls_preds[i] = cls_preds[i][bs_indices, cmd]
            reg_preds[i] = reg_preds[i][bs_indices, cmd]

        # rescore
        if self.with_rescore and len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0:
            for anchor_type in self.anchor_types:
                if anchor_type == ("temp", "2hz"):
                    idx = self.anchor_types.index(anchor_type)
                    ego_fut_mode = reg_preds[idx].shape[1]
                    if self.rescore_mode == "splat":  # 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)"
                        cls_preds[idx], _ = self.rescore_splat(
                            cls_preds[idx], reg_preds[idx], motion_cls, motion_reg, det_anchors, det_confidence)
                    else:
                        cls_preds[idx], _ = self.rescore(
                            cls_preds[idx], reg_preds[idx], motion_cls, motion_reg, det_anchors, det_confidence, ego_fut_mode=ego_fut_mode)

        # todo notice: temp & spat plan share the same pred cls score
        # todo while speed plan share the same cls score in the same speed areas
        # todo which means that they share the rescored cls score (including self.anchor_refer)

        # 수정(2026-10-09): 정성 시각화(계획 모드별 확률)용 — 명령으로 고른 묶음의 전 모드 궤적과 점수를 보관.
        #   선택·추론 결과는 바꾸지 않는다(복사본만 저장). 확률 = 그 명령 묶음 안 logit 의 softmax(rescore 반영 후).
        _ref = self.anchor_types.index(self.anchor_refer)
        self._vis_modes = (reg_preds[_ref].detach(), cls_preds[_ref].detach())

        # step2. select modality
        # 분석: 최종 계획 = anchor_refer 묶음의 (재채점된) 점수 argmax 모드 하나. 이 mode_idx 가 모든 묶음(temp/spat/speed)에 공유된다.
        mode_idx = self.anchor_types.index(self.anchor_refer)
        mode_idx = cls_preds[mode_idx].argmax(dim=-1)
        for i, anchor_type in enumerate(self.anchor_types):
            cls_preds[i] = cls_preds[i][bs_indices, mode_idx]
            reg_preds[i] = reg_preds[i][bs_indices, mode_idx]

        return cls_preds, reg_preds

    def rescore(self,
                plan_cls,
                plan_reg,
                motion_cls,
                motion_reg,
                det_anchors,
                det_confidence,
                score_thresh=0.15,
                static_dis_thresh=0.5,
                dim_scale=1.1,
                num_motion_mode=1,
                offset=None,  # 수정(2026-11-06): None → self.rescore_ego_offset(생성자 인자). #이전 offset=0.5
                ego_fut_ts=None,
                ego_fut_mode=None
    ):
        if offset is None:  # 수정(2026-11-06): 오프셋 기본값을 config 로 받는다
            offset = self.rescore_ego_offset  # 수정(2026-11-06): 생성자 인자 rescore_ego_offset 값을 쓴다
        if ego_fut_ts is None:
            ego_fut_ts = self.ego_fut_ts
        if ego_fut_mode is None:
            ego_fut_mode = self.ego_fut_mode
        def cat_with_zero(traj):
            zeros = traj.new_zeros(traj.shape[:-2] + (1, 2))
            traj_cat = torch.cat([zeros, traj], dim=-2)
            return traj_cat

        def get_yaw(traj, start_yaw=np.pi / 2):
            yaw = traj.new_zeros(traj.shape[:-1])
            yaw[..., 1:-1] = torch.atan2(
                traj[..., 2:, 1] - traj[..., :-2, 1],
                traj[..., 2:, 0] - traj[..., :-2, 0],
            )
            yaw[..., -1] = torch.atan2(
                traj[..., -1, 1] - traj[..., -2, 1],
                traj[..., -1, 0] - traj[..., -2, 0],
            )
            yaw[..., 0] = start_yaw
            # for static object, estimated future yaw would be unstable
            start = traj[..., 0, :]
            end = traj[..., -1, :]
            dist = torch.linalg.norm(end - start, dim=-1)
            mask = dist < static_dis_thresh
            start_yaw = yaw[..., 0].unsqueeze(-1)
            yaw = torch.where(
                mask.unsqueeze(-1),
                start_yaw,
                yaw,
            )
            return yaw.unsqueeze(-1)

        ## ego
        bs = plan_reg.shape[0]
        plan_reg_cat = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros(bs, ego_fut_mode, ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor(self.ego_size) * dim_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat, self.ego_start_yaw)  # 수정(2026-11-06): 전진축 규약을 config 로(NAVSIM +x 전진 → 0.0). #이전 get_yaw(plan_reg_cat) = π/2 고정

        ## motion
        motion_reg = motion_reg[..., :ego_fut_ts, :]
        motion_reg = cat_with_zero(motion_reg) + det_anchors[:, :, None, None, :2]
        _, motion_mode_idx = torch.topk(motion_cls, num_motion_mode, dim=-1)
        motion_mode_idx = motion_mode_idx[..., None, None].repeat(1, 1, 1, ego_fut_ts + 1, 2)
        motion_reg = torch.gather(motion_reg, 2, motion_mode_idx)

        motion_box = motion_reg.new_zeros(motion_reg.shape[:-1] + (7,))
        motion_box[..., [X, Y]] = motion_reg
        motion_box[..., [W, L, H]] = det_anchors[..., None, None, [W, L, H]].clamp(max=5.0).exp()  # 수정: exp overflow(inf) 원천차단
        box_yaw = torch.atan2(
            det_anchors[..., SIN_YAW],
            det_anchors[..., COS_YAW],
        )
        motion_box[..., [YAW]] = get_yaw(motion_reg, box_yaw.unsqueeze(-1))

        filter_mask = det_confidence < score_thresh
        motion_box[filter_mask] = 1e6

        ego_box = ego_box[..., 1:, :]
        motion_box = motion_box[..., 1:, :]

        bs, num_ego_mode, ts, _ = ego_box.shape
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1).flatten(0, -2)
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1).flatten(0, -2)

        ego_box[:, X] += offset * torch.cos(ego_box[:, YAW])  # 수정(2026-11-06): flatten 뒤 (N,7) 이라 열 색인. #이전 ego_box[0] += ...(0 번 행 전체를 바꿔 오프셋 미적용·행 0 파손)
        ego_box[:, Y] += offset * torch.sin(ego_box[:, YAW])  # 수정(2026-11-06): 같은 이유. #이전 ego_box[1] += ...(1 번 행 파손)
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        col = col.flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False  # for case that all modes collide, no need to rescore
        score_offset = col.float() * -999
        plan_cls = plan_cls + score_offset

        return plan_cls, all_col

    def rescore_splat(self, plan_cls, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence,
                      score_thresh=0.15, static_dis_thresh=0.5, dim_scale=1.1, sigma_v=None, penalty=None):
        """수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)" — 파일 머리 설명의 부드러운 점유 벌점.
        plan_cls (bs, M), plan_reg (bs, M, T, 2) 누적, motion_cls (bs, A, K) sigmoid, motion_reg (bs, A, K, Tm, 2) 누적 변위,
        det_anchors (bs, A, 11), det_confidence (bs, A). score_thresh·static_dis_thresh·dim_scale 은 rescore 와 같은 값.
        반환 (순위 점수 log σ(plan_cls) + λ log(1 − P_m) (bs, M), all_col = False (bs,)) — rescore 와 같은 형식(argmax 로 모드 선택).
        수정(2026-11-10): 검토 — 반환값은 logit 이 아니라 로그 확률 점수다(위 설명), 입력은 float32 로 계산."""
        sigma_v = self.splat_sigma_v if sigma_v is None else float(sigma_v)
        penalty = self.splat_penalty if penalty is None else float(penalty)
        if sigma_v is None or penalty is None:
            raise ValueError("rescore_mode='splat' 은 splat_sigma_v·splat_penalty 가 필요하다 — train 분할에서 "
                             "tools/select_splat_rescore.py 로 고른 값을 --cfg-options 로 넘길 것(val 로 고르지 않는다)")
        plan_cls, plan_reg, motion_cls, motion_reg = plan_cls.float(), plan_reg.float(), motion_cls.float(), motion_reg.float()  # 수정(2026-11-10): 검토 — float32
        det_anchors, det_confidence = det_anchors.float(), det_confidence.float()
        bs, M, T, _ = plan_reg.shape
        hz = float(str(self.anchor_refer[1]).lower().replace("hz", ""))
        dt = 1.0 / hz
        zeros = plan_reg.new_zeros(bs, M, 1, 2)
        ego_cat = torch.cat([zeros, plan_reg], dim=-2)
        ego_yaw = traj_yaw(ego_cat, self.ego_start_yaw, static_dis_thresh)[..., 1:]          # (bs, M, T) 종전 get_yaw 규칙
        off = self.rescore_ego_offset
        ego_xy = plan_reg + off * torch.stack([torch.cos(ego_yaw), torch.sin(ego_yaw)], -1)  # 종전 자차 박스 중심(전방 오프셋)
        ego_cov = box_cov(self.ego_size[0] * dim_scale, self.ego_size[1] * dim_scale, ego_yaw)

        mreg = motion_reg[..., :T, :]
        K = mreg.shape[2]
        mcat = torch.cat([mreg.new_zeros(mreg.shape[:-2] + (1, 2)), mreg], dim=-2) + det_anchors[:, :, None, None, :2]
        box_yaw = torch.atan2(det_anchors[..., SIN_YAW], det_anchors[..., COS_YAW])
        ag_yaw = traj_yaw(mcat, box_yaw[..., None], static_dis_thresh)[..., 1:]              # (bs, A, K, T)
        dims = det_anchors[..., [W, L]].clamp(max=5.0).exp()                                  # rescore 와 같은 크기 복원
        ag_cov = box_cov(dims[..., 0, None, None], dims[..., 1, None, None], ag_yaw)
        valid = (det_confidence >= score_thresh).to(plan_reg.dtype)
        p = motion_cls / motion_cls.sum(-1, keepdim=True).clamp_min(1e-12)
        w = (det_confidence * valid)[..., None] * p                                           # (bs, A, K)
        w = w[..., None].expand(-1, -1, -1, T)
        sig = sigma_v * dt * torch.arange(1, T + 1, dtype=plan_reg.dtype, device=plan_reg.device)
        P = splat_collision_prob(ego_xy, ego_cov, mcat[..., 1:, :], ag_cov, w, sig)            # (bs, M, T)
        # 분석: P[b, m, t] = 모드 m 자차 상자가 시점 t 에 (검출 점수 × 운동 모드 확률 가중) 에이전트 Gaussian 과 겹칠 확률(def:splat 의 P_m(t)).
        # 분석:   σ_u(t) = sigma_v · t · Δt (최종 nuScenes σ_v = 0 → 위치 불확실성 없음). Pm = max_t P (가장 위험한 시점).
        Pm = P.max(-1).values
        plan_cls = torch.nn.functional.logsigmoid(plan_cls) + penalty * torch.log((1.0 - Pm).clamp_min(1e-6))  # 수정(2026-11-10): 검토 — #이전 plan_cls + penalty * log(1−P)
        self._splat_last_P = Pm.detach()   # 진단용(값에 영향 없음)
        return plan_cls, torch.zeros(bs, dtype=torch.bool, device=plan_cls.device)

    def rescore_speed(self, speed_dict, det_output, motion_output):
        if self.rescore_mode == "splat":  # 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가)" — 속도 앵커 경로는 미지원(조용히 box 로 바꾸지 않음)
            raise NotImplementedError("rescore_mode='splat' 은 시간 앵커(temp, 2hz) 경로만 지원한다(rescore_speed 미지원)")
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values

        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1].cumsum(-2)

        if "2hz" in speed_dict and self.speed_refer[1] == '2hz':
            speed_cls = speed_dict["2hz"]["cls_preds"].permute(1, 0)
            speed_reg = speed_dict["2hz"]["reg_preds"].unsqueeze(0)
            rescore_plan_reg = speed_reg
            rescore_motion_reg = motion_reg
        elif "5hz" in speed_dict and self.speed_refer[1] == '5hz':
            speed_cls = speed_dict["5hz"]["cls_preds"].permute(1, 0)
            speed_reg = speed_dict["5hz"]["reg_preds"].unsqueeze(0)
            rescore_plan_reg = speed_reg[:, :, [2, 5]]  # approxmite
            rescore_motion_reg = motion_reg[:, :, :, [0, 1]]
        else:
            raise NotImplementedError

        speed_cls, all_col = self.rescore(speed_cls, rescore_plan_reg, motion_cls, rescore_motion_reg,
                                          det_anchors, det_confidence, \
                                          ego_fut_ts=rescore_plan_reg.shape[2],
                                          ego_fut_mode=rescore_plan_reg.shape[1])

        for speed_type in speed_dict:
            speed_dict[speed_type]["cls_preds"] = speed_cls.permute(1, 0)
            speed_dict[speed_type]["reg_preds"] = speed_dict[speed_type]["reg_preds"] * (1 - all_col.float())

        return speed_dict