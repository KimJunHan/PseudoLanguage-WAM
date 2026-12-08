# 학생(LaQ-AD, HiP-AD 기반) 폐루프 전처리 경량화 — 재학습 없음, 모델·계획 계산은 그대로. hipad_runner.LITE_PRESETS 의 S1 과 같은 방법.
#   (1) JPEG(q=20) 왕복 6 카메라를 스레드 병렬(cv2 는 GIL 을 놓음, 출력 비트 동일)
#   (2) mmcv 전처리(ResizeCropFlipImage PIL bicubic → NormalizeMultiviewImage → NuScenesSparse4DAdaptor → Collect)를 GPU 로 재현
#       (antialias bicubic, 화소 ±1 수준 차이 — check_student_lite.py 로 원래 경로와 비교)
#   WAM_LITE_PRE=1 일 때 wam_cascade_agent.setup 이 stage_timer 보다 먼저 install(agent) 을 부른다.
#   방법: SparseAgent.tick 을 같은 내용의 병렬판으로 바꾸고, agent.inference_only_pipeline 을 GPU 판으로, 기반 모듈의 collate 를
#         "이미 텐서인 입력은 그대로 통과" 판으로 바꾼다(run_step 본문은 손대지 않음).
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_POOL = ThreadPoolExecutor(6)
_MARK = "_student_lite_ready"
_DUMMY = np.zeros((2, 2, 3), np.uint8)       # 학생이 추론하지 않는 틱(student_graph 주기 낮추기)의 자리표시 영상 — 교사·학생 어디에도 쓰이지 않는다


def _jpeg(img):
    img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make_tick(CAMERA):
    def tick(self, input_data):
        """hipad_b2d_agent.SparseAgent.tick 과 같은 내용, JPEG 왕복만 병렬."""
        self.step += 1
        skip = getattr(self, "stu_skip", None)
        if skip is not None and skip():          # 이 틱은 학생 추론·교사 갱신이 없다(student_graph.Decimate 가 확인) → JPEG 왕복 생략
            imgs = {c: _DUMMY for c in CAMERA}
        else:
            imgs = dict(zip(CAMERA, _POOL.map(lambda c: _jpeg(input_data[c][1]), CAMERA)))
        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
        pos = self.gps_to_location(gps)
        waypoint_routes = self._route_planner.run_step(pos)
        if len(waypoint_routes) >= 3:
            target_xy, target_xy_next = waypoint_routes[1][0], waypoint_routes[2][0]
            command, command_next = waypoint_routes[0][1], waypoint_routes[1][1]
        elif len(waypoint_routes) == 2:
            target_xy = target_xy_next = waypoint_routes[1][0]
            command = command_next = waypoint_routes[0][1]
        else:
            target_xy = target_xy_next = waypoint_routes[0][0]
            command = command_next = waypoint_routes[0][1]
        if math.isnan(compass):
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)
        return {'imgs': imgs, 'gps': gps, 'pos': pos, 'bev': bev, 'speed': speed, 'compass': compass,
                'acceleration': acceleration, 'angular_velocity': angular_velocity, 'target_xy': target_xy,
                'target_xy_next': target_xy_next, 'command': command, 'command_next': command_next}
    return tick


class GpuPipe:
    """ResizeCropFlipImage + NormalizeMultiviewImage(to_rgb) + NuScenesSparse4DAdaptor + Collect 의 GPU 판(hipad_runner._gpu_inputs 와 같음)."""

    def __init__(self, norm, device="cuda", agent=None):
        self.dev = device
        self.agent = agent
        self.mean = torch.tensor(norm["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(norm["std"], device=device).view(1, 3, 1, 1)
        self.to_rgb = bool(norm.get("to_rgb", True))

    @torch.no_grad()
    def __call__(self, inp):
        a = inp["aug_config"]
        (nW, nH), (x0, y0, x1, y1), r = a["resize_dims"], a["crop"], a["resize"]
        skip = getattr(self.agent, "stu_skip", None)
        if skip is not None and skip():          # 추론하지 않는 틱: 영상 올리기·크기 바꾸기 생략(모델은 직전 출력을 쓴다)
            z = torch.zeros(1)
            return {"img": z, "img_metas": [dict(timestamp=inp["timestamp"])], "projection_mat": z, "image_wh": z,
                    "gt_ego_fut_cmd": z, "timestamp": z, "target_point": z, _MARK: True}
        x = torch.from_numpy(np.stack(inp["img"])).to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float()   # N,3,H,W (BGR)
        x = F.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False, antialias=True)
        x = x.round_().clamp_(0, 255)[:, :, y0:y1, x0:x1]
        if self.to_rgb:
            x = x[:, [2, 1, 0]]
        x = ((x - self.mean) / self.std).unsqueeze(0).contiguous()
        aug = np.eye(4)
        aug[0, 0] = aug[1, 1] = r
        aug[0, 2], aug[1, 2] = -x0, -y0
        proj = np.float32(np.stack([aug @ m for m in inp["lidar2img"]]))[None]
        l2g = inp["lidar2global"]
        d = self.dev
        out = dict(img=x,
                   img_metas=[dict(T_global=l2g, T_global_inv=np.linalg.inv(l2g), timestamp=inp["timestamp"], scene_token=inp["scene_token"])],
                   projection_mat=torch.from_numpy(proj).to(d),
                   image_wh=torch.tensor([[[x1 - x0, y1 - y0]] * len(inp["img"])], dtype=torch.float32, device=d),
                   gt_ego_fut_cmd=torch.from_numpy(np.asarray(inp["gt_ego_fut_cmd"], np.float32))[None].to(d),
                   timestamp=torch.tensor([inp["timestamp"]], dtype=torch.float64, device=d),
                   target_point=torch.from_numpy(np.asarray(inp["target_point"], np.float32))[None].to(d))
        out[_MARK] = True
        torch.cuda.synchronize()
        return out


def install(agent, cfg_norm=None):
    base_cls = next(c for c in type(agent).__mro__ if c.__name__ == "SparseAgent")
    mod = sys.modules[base_cls.__module__]
    base_cls.tick = make_tick(mod.CAMERA)
    orig_collate = mod.mm_collate_to_batch_form

    def collate(batch, *a, **k):
        if len(batch) == 1 and isinstance(batch[0], dict) and batch[0].get(_MARK):
            b = dict(batch[0]); b.pop(_MARK)
            return b
        return orig_collate(batch, *a, **k)
    mod.mm_collate_to_batch_form = collate
    if cfg_norm is None:
        cfg_norm = next(p for p in agent.inference_only_pipeline.transforms if type(p).__name__ == "NormalizeMultiviewImage")
        cfg_norm = dict(mean=cfg_norm.mean.tolist(), std=cfg_norm.std.tolist(), to_rgb=cfg_norm.to_rgb)
    agent._orig_pipeline = agent.inference_only_pipeline
    agent.inference_only_pipeline = GpuPipe(cfg_norm, agent=agent)
    print(f"[student-lite] JPEG 병렬 6 · GPU 전처리 (정규화 {cfg_norm})", flush=True)
