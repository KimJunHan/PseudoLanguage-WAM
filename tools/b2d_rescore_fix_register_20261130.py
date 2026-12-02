# 수정(2026-11-30): 새 파일 — B2D 폐쇄루프 정지 실패 후처리 수정(docs/b2d_agent_fix_20261130.md, 사용자 결정 11-30 "B2D DS·SR 개선 방법으로 진행").
#   원본 models/head/motion_planning/plan_decoder.py(SparsePlanDecoder)는 한 줄도 고치지 않는다. 하위 클래스를 새 이름으로 등록하고
#   config 의 custom_imports 로 불러 plan_decoder.type 만 바꿔 쓴다(학습·다른 평가 경로 무영향, 디코더는 매개변수 없음 → state_dict 무관).
"""SparsePlanDecoderRescoreFix — rescore 수정 (a)·(c) + (b) 그림자 기록.

(a) exclude_classes: 검출 클래스(argmax)가 목록에 있으면 rescore 충돌 대상에서 뺀다(두 경로: select 의 temp 2hz, rescore_speed).
    B2D 'others' = static.prop.dirtdebris01/02 뿐(체크포인트·config name_mapping). CARLA ControlLoss 흙더미는 밟고 지나가는 소품인데
    rescore 가 장애물로 보아 흙더미 앞에서 모든 속도 모드 충돌(all_col) → 0 궤적 → 정지(220 기록: 진단 C3, 흙더미 앞 all_col 비율 0.72–0.89).
    클래스 목록은 데이터 정의로 정해지므로 고를 값이 없다.
(c) allcol_debounce=N(홀수 ≥ 3, 틱 수): rescore_speed 의 all_col 판정(이진, 검출 확신도 문턱 근처에서 틱마다 뒤집힘)을 최근 N 틱 다수결로 바꾼다.
    다수결 > N/2 이면 0 궤적(원본 동작), 아니면 원본의 '전부 충돌 아님' 처리(충돌 모드 −999). 대칭(정지·출발 어느 쪽으로도 치우치지 않음).
    220 기록: 실패 경로 정지 시간의 45 % 가 0 궤적과 non-zero 가 2 s 창 안에서 섞이는 떨림 구간, PID 는 0 궤적 한 틱에 brake=1.
    상태는 디코더 인스턴스에 있다(에이전트가 경로마다 모델을 새로 만들므로 경로마다 초기화). 배치 1 전용. 개루프 평가에는 쓰지 않는다.
(b) 그림자 기록(shadow_unavoidable=True): 동작은 바꾸지 않고, t = 0 에 이미 자차 박스(×dim_scale, 전방 오프셋)와 겹친 물체 수와
    그 물체를 빼면 all_col 이 풀리는지를 fix_last 에 남긴다. 220 기록에는 검출 결과가 저장돼 있지 않아 (b) 수정의 효과를 보일 수 없었다
    (docs/b2d_agent_fix_20261130.md §1.3) — 선택 실행에서 근거 자료를 모으는 용도.
"""
import collections
import importlib
import sys

import torch

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
_pd = importlib.import_module(_base + ".models.head.motion_planning.plan_decoder")
_b3 = importlib.import_module(_base + ".models.common.box3d")

from mmdet.core.bbox.builder import BBOX_CODERS  # noqa: E402

SparsePlanDecoder = _pd.SparsePlanDecoder
check_collision = _pd.check_collision
X, Y, W, L, H, YAW, SIN_YAW, COS_YAW = _b3.X, _b3.Y, _b3.W, _b3.L, _b3.H, _b3.YAW, _b3.SIN_YAW, _b3.COS_YAW


@BBOX_CODERS.register_module()
class SparsePlanDecoderRescoreFix(SparsePlanDecoder):
    def __init__(self, exclude_classes=(), allcol_debounce=0, shadow_unavoidable=False, **kwargs):
        super().__init__(**kwargs)
        if self.rescore_mode != "box":
            raise ValueError("SparsePlanDecoderRescoreFix 는 rescore_mode='box' 만 지원")
        self.exclude_classes = tuple(int(c) for c in exclude_classes)
        n = int(allcol_debounce or 0)
        if n and (n < 3 or n % 2 == 0):
            raise ValueError(f"allcol_debounce={n}: 0(끔) 또는 3 이상 홀수")
        self.allcol_debounce = n
        self._hist = collections.deque(maxlen=max(n, 1))
        self.shadow_unavoidable = bool(shadow_unavoidable)
        self._cur_labels = None
        self.fix_last = {}   # 진단(값에 영향 없음)

    # ------------------------------------------------------------ 충돌 계산(원본 rescore 와 같은 상자·시점·문턱·오프셋)
    def _collisions(self, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, labels, ego_fut_ts, ego_fut_mode,
                    score_thresh=0.15, static_dis_thresh=0.5, dim_scale=1.1, num_motion_mode=1, offset=None):
        """반환 col (bs, M, A, Kt, T) bool, overlap0 (bs, A) bool(t = 0 자차 박스와 이미 겹침 — 그림자 기록용)."""
        offset = self.rescore_ego_offset if offset is None else offset

        def cat_with_zero(traj):
            return torch.cat([traj.new_zeros(traj.shape[:-2] + (1, 2)), traj], dim=-2)

        def get_yaw(traj, start_yaw):
            yaw = traj.new_zeros(traj.shape[:-1])
            yaw[..., 1:-1] = torch.atan2(traj[..., 2:, 1] - traj[..., :-2, 1], traj[..., 2:, 0] - traj[..., :-2, 0])
            yaw[..., -1] = torch.atan2(traj[..., -1, 1] - traj[..., -2, 1], traj[..., -1, 0] - traj[..., -2, 0])
            yaw[..., 0] = start_yaw
            dist = torch.linalg.norm(traj[..., -1, :] - traj[..., 0, :], dim=-1)
            return torch.where((dist < static_dis_thresh).unsqueeze(-1), yaw[..., 0].unsqueeze(-1), yaw).unsqueeze(-1)

        bs = plan_reg.shape[0]
        pc = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros(bs, ego_fut_mode, ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = pc
        ego_box[..., [W, L, H]] = ego_box.new_tensor(self.ego_size) * dim_scale
        ego_box[..., [YAW]] = get_yaw(pc, self.ego_start_yaw)
        ego_box[..., X] += offset * torch.cos(ego_box[..., YAW])   # 원본(11-06 수정판) flatten 뒤 열 색인 적용과 같은 값
        ego_box[..., Y] += offset * torch.sin(ego_box[..., YAW])

        mreg = cat_with_zero(motion_reg[..., :ego_fut_ts, :]) + det_anchors[:, :, None, None, :2]
        _, idx = torch.topk(motion_cls, num_motion_mode, dim=-1)
        mreg = torch.gather(mreg, 2, idx[..., None, None].repeat(1, 1, 1, ego_fut_ts + 1, 2))
        motion_box = mreg.new_zeros(mreg.shape[:-1] + (7,))
        motion_box[..., [X, Y]] = mreg
        motion_box[..., [W, L, H]] = det_anchors[..., None, None, [W, L, H]].clamp(max=5.0).exp()
        box_yaw = torch.atan2(det_anchors[..., SIN_YAW], det_anchors[..., COS_YAW])
        motion_box[..., [YAW]] = get_yaw(mreg, box_yaw.unsqueeze(-1))

        valid = det_confidence >= score_thresh
        if self.exclude_classes and labels is not None:
            for c in self.exclude_classes:
                valid = valid & (labels != c)
        motion_box[~valid] = 1e6

        A, Kt = motion_box.shape[1], motion_box.shape[2]
        overlap0 = torch.zeros(bs, A, dtype=torch.bool, device=det_anchors.device)
        if self.shadow_unavoidable:
            e0 = ego_box[:, 0, 0]
            o0 = motion_box[:, :, 0, 0]
            overlap0 = check_collision(e0[:, None].expand(-1, A, -1).reshape(-1, 7), o0.reshape(-1, 7)).reshape(bs, A) & valid

        eb = ego_box[..., 1:, :]
        mb = motion_box[..., 1:, :]
        M, T = eb.shape[1], eb.shape[2]
        eb = eb[:, None, None].repeat(1, A, Kt, 1, 1, 1).flatten(0, -2)
        mb = mb.unsqueeze(3).repeat(1, 1, 1, M, 1, 1).flatten(0, -2)
        col = check_collision(eb, mb).reshape(bs, A, Kt, M, T).permute(0, 3, 1, 2, 4)
        return col, overlap0

    # ------------------------------------------------------------ temp 2hz 경로(select 안): (a)만. all_col 이면 벌점 없음(원본 의미)
    def select(self, ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        self._cur_labels = det_output["classification"][-1].argmax(dim=-1) if len(det_output["prediction"]) > 0 else None
        return super().select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)

    def rescore(self, plan_cls, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, score_thresh=0.15,
                static_dis_thresh=0.5, dim_scale=1.1, num_motion_mode=1, offset=None, ego_fut_ts=None, ego_fut_mode=None):
        ego_fut_ts = self.ego_fut_ts if ego_fut_ts is None else ego_fut_ts
        ego_fut_mode = self.ego_fut_mode if ego_fut_mode is None else ego_fut_mode
        sh = self.shadow_unavoidable
        self.shadow_unavoidable = False   # 이 경로는 그림자 기록 안 함
        try:
            col, _ = self._collisions(plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, self._cur_labels,
                                      ego_fut_ts, ego_fut_mode, score_thresh, static_dis_thresh, dim_scale, num_motion_mode, offset)
        finally:
            self.shadow_unavoidable = sh
        colm = col.flatten(2, -1).any(dim=-1)
        all_col = colm.all(dim=-1)
        colm[all_col] = False
        return plan_cls + colm.float() * -999, all_col

    # ------------------------------------------------------------ 속도 경로: (a) + (c) + (b) 그림자
    def rescore_speed(self, speed_dict, det_output, motion_output):
        det_cls = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_conf = det_cls.max(dim=-1).values
        labels = det_cls.argmax(dim=-1)
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1].cumsum(-2)
        if "2hz" in speed_dict and self.speed_refer[1] == "2hz":
            speed_cls = speed_dict["2hz"]["cls_preds"].permute(1, 0)
            rplan = speed_dict["2hz"]["reg_preds"].unsqueeze(0); rmot = motion_reg
        elif "5hz" in speed_dict and self.speed_refer[1] == "5hz":
            speed_cls = speed_dict["5hz"]["cls_preds"].permute(1, 0)
            rplan = speed_dict["5hz"]["reg_preds"].unsqueeze(0)[:, :, [2, 5]]; rmot = motion_reg[:, :, :, [0, 1]]   # 원본과 같은 근사
        else:
            raise NotImplementedError
        if speed_cls.shape[0] != 1:
            raise NotImplementedError("SparsePlanDecoderRescoreFix.rescore_speed 는 배치 1 전용")
        col, overlap0 = self._collisions(rplan, motion_cls, rmot, det_anchors, det_conf, labels, rplan.shape[2], rplan.shape[1])
        colm = col.flatten(2, -1).any(dim=-1)            # (1, M)
        raw = bool(colm.all(dim=-1)[0])
        info = dict(all_col_raw=raw)
        if self.shadow_unavoidable:
            col_wo = col & ~overlap0[:, None, :, None, None]
            info.update(n_overlap0=int(overlap0.sum()), all_col_without_overlap0=bool(col_wo.flatten(2, -1).any(-1).all(-1)[0]))
        if self.allcol_debounce:
            self._hist.append(raw)
            eff = sum(self._hist) * 2 > len(self._hist) if len(self._hist) == self.allcol_debounce else raw   # 창이 차기 전에는 원본
            info.update(all_col_eff=eff, hist_n=len(self._hist))
        else:
            eff = raw
        all_col = torch.tensor([eff], device=colm.device)
        colm[all_col] = False
        speed_cls = speed_cls + colm.float() * -999
        for st in speed_dict:
            speed_dict[st]["cls_preds"] = speed_cls.permute(1, 0)
            speed_dict[st]["reg_preds"] = speed_dict[st]["reg_preds"] * (1 - all_col.float())
        self.fix_last = info
        return speed_dict
