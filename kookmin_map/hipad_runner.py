"""HiP-AD 추론 래퍼 (Bench2Drive agent의 run_step 입력 구성을 그대로 재현, 제어/플래너 제거).

사용:
    r = HipadRunner()
    out = r.infer(imgs_bgr, calib.build(cams), step)   # 3D 박스 (lidar 좌표)
"""
import importlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.parallel import DataContainer
from mmcv.parallel.collate import collate
from mmcv.runner import load_checkpoint, wrap_fp16_model
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector
from pyquaternion import Quaternion

from calib import CAMERA, LIDAR2EGO

HIPAD_ROOT = os.environ.get("HIPAD_ROOT", "/opt/HiP-AD")
CFG = f"{HIPAD_ROOT}/projects/configs/hipad_b2d_stage2.py"
CKPT = f"{HIPAD_ROOT}/ckpts/hipad_stage2.pth"
DET_CLASSES = ["car", "van", "truck", "bicycle", "traffic_sign",
               "traffic_cone", "traffic_light", "pedestrian", "others"]


# 경량화 프리셋 (재학습 없음). 속도/정확도: scripts/bench_lite.py
_NO_MOTION = ("det", "map", "plan", "ego")
LITE_PRESETS = {
    "full": dict(),                                                       # 원본 경로
    "S1": dict(jpeg_workers=6, gpu_preprocess=True),                      # 출력 사실상 동일, ~2x
    "S2": dict(jpeg_workers=6, gpu_preprocess=True, tasks=_NO_MOTION),    # + motion head 생략
    "S3": dict(jpeg_workers=6, gpu_preprocess=True, tasks=_NO_MOTION, num_layers=4),  # + decoder 4층
    "S4": dict(jpeg_workers=6, gpu_preprocess=True, tasks=_NO_MOTION, num_layers=3),  # + decoder 3층
}


def _jpeg(img, q):
    """B2D agent 와 동일: JPEG(q=20) 압축 후 복원 (학습 데이터 분포와 맞춤)."""
    if not q:
        return img
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _set_key(node, key, value):
    """mmcv Config(dict/list 중첩) 안의 모든 key 를 value 로 교체."""
    if isinstance(node, dict):
        for k in list(node.keys()):
            if k == key:
                node[k] = value
            else:
                _set_key(node[k], key, value)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _set_key(v, key, value)


class HipadRunner:
    def __init__(self, cfg_path=CFG, ckpt_path=CKPT, frame_rate=20, device="cuda",
                 jpeg_quality=20, tasks=None, jpeg_workers=1, gpu_preprocess=False, num_layers=None):
        """경량화(재학습 없음) 옵션
        tasks: None=원본 task_select(det,map,plan,ego,motion). 예) ("det",) → det 외 task 의 refine head·후처리를 생략.
               query(det/map/plan/ego)는 그대로 decoder 를 통과한다 (HiP-AD 코드가 query_select 에 map 등이 있다고 가정).
               다만 생략된 task 의 anchor 가 refine 되지 않아 det 출력이 약간 달라질 수 있다 (bench 로 확인).
        jpeg_workers: >1 이면 6 카메라 JPEG 왕복을 스레드 병렬 처리 (출력 동일, 속도만 향상).
        gpu_preprocess: resize(PIL bicubic)·crop·normalize 를 GPU 에서 수행 (antialias bicubic, 화소 오차 ±1 수준).
        num_layers: decoder 조기 종료 층수 (원본 6). 각 층에 refine head 가 있어(deep supervision) 앞 층 출력도 유효.
        """
        cwd = os.getcwd()
        os.chdir(HIPAD_ROOT)                       # plugin_dir 이 상대경로
        if HIPAD_ROOT not in sys.path:             # projects.mmdet3d_plugin import 가능하게
            sys.path.insert(0, HIPAD_ROOT)
        cfg = Config.fromfile(cfg_path)
        if tasks is not None:
            _set_key(cfg.model, "task_select", list(tasks))
        if num_layers is not None:
            h = cfg.model.head.onedecoder_head
            n_first = h.operation_order.index("refine") + 1          # 첫 층(single-frame) op 수
            n_temp = (len(h.operation_order) - n_first) // (h.operation_order.count("refine") - 1)
            h.operation_order = h.operation_order[: n_first + n_temp * (num_layers - 1)]
        cfg.model.head.onedecoder_head.with_close_loop = True
        if hasattr(cfg.model.head, "evaluate_bench2dive"):
            cfg.model.head.evaluate_bench2dive = False
        importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
        self.model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
        if cfg.get("fp16", None) is not None:
            wrap_fp16_model(self.model)
        load_checkpoint(self.model, ckpt_path, map_location="cpu", strict=False)
        self.model.to(device).eval()
        os.chdir(cwd)

        self.pipeline = Compose([p for p in cfg.inference_only_pipeline
                                 if p["type"] not in ("LoadMultiViewImageFromFiles",
                                                      "LoadMultiViewImageFromFilesInCeph")])
        self.aug = cfg.data_aug_conf
        self.frame_rate = frame_rate
        self.device = device
        self.jpeg_q = jpeg_quality
        self.tasks = tasks
        self._pool = ThreadPoolExecutor(jpeg_workers) if jpeg_workers > 1 else None
        self.gpu_pre = gpu_preprocess
        n = cfg.img_norm_cfg
        self._mean = torch.tensor(n["mean"], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(n["std"], device=device).view(1, 3, 1, 1)
        self._to_rgb = n.get("to_rgb", True)

    def _aug_config(self):
        H, W = self.aug["H"], self.aug["W"]
        fH, fW = self.aug["final_dim"]
        resize = max(fH / H, fW / W)
        nW, nH = int(W * resize), int(H * resize)
        crop_h = int((1 - np.mean(self.aug["bot_pct_lim"])) * nH) - fH
        crop_w = int(max(0, nW - fW) / 2)
        return dict(resize=resize, resize_dims=(nW, nH),
                    crop=(crop_w, crop_h, crop_w + fW, crop_h + fH),
                    flip=False, rotate=0, rotate_3d=0)

    def _jpeg_all(self, imgs_bgr):
        if self._pool is None:
            return [_jpeg(imgs_bgr[c], self.jpeg_q) for c in CAMERA]
        return list(self._pool.map(lambda c: _jpeg(imgs_bgr[c], self.jpeg_q), CAMERA))

    @torch.no_grad()
    def infer(self, imgs_bgr, calib, step, ego_xy=(0.0, 0.0), ego_theta=0.0,
              speed=0.0, command=4, target_point=(0.0, 20.0), score_thr=0.3, map_thr=0.3,
              timestamp=None):
        """imgs_bgr: {cam: HxWx3 uint8 BGR}. calib: calib.build() 결과.
        command: Bench2Drive 원본 값(1~6, 4=LANEFOLLOW). target_point: lidar 좌표 [m] (x 우측, y 전방 → 정면 20m = (0, 20)).
        반환: dict(boxes[N,>=7], scores, labels, names)  — boxes 는 lidar 좌표.
        """
        inp = dict(folder="", scene_token="", frame_idx=0,
                   timestamp=step / self.frame_rate if timestamp is None else timestamp,
                   img=self._jpeg_all(imgs_bgr),
                   lidar2img=np.stack([calib["lidar2img"][c] for c in CAMERA]),
                   lidar2cam=np.stack([calib["lidar2cam"][c] for c in CAMERA]),
                   aug_config=self._aug_config())

        status = np.zeros(6, np.float32)
        status[0] = speed
        inp["custom_status"] = status
        cmd = command - 1
        onehot = np.zeros(6, np.float32)
        onehot[cmd] = 1
        inp["command"], inp["gt_ego_fut_cmd"] = cmd, onehot
        inp["target_point"] = np.asarray(target_point, np.float32)
        inp["target_point_next"] = inp["target_point"]

        ego2world = np.eye(4)
        ego2world[:3, :3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[:2, 3] = ego_xy
        l2g = ego2world @ LIDAR2EGO
        inp.update(l2g_r_mat=l2g[:3, :3], l2g_t=l2g[:3, 3], lidar2global=l2g)
        fH, fW = self.aug["final_dim"]
        inp["image_wh"] = np.array([[fW, fH]] * len(CAMERA), np.float32)

        if self.gpu_pre:
            inp = self._gpu_inputs(inp)
        else:
            inp = self._cpu_inputs(inp)

        out = self.model(img=inp["img"], img_metas=inp["img_metas"],
                         projection_mat=inp["projection_mat"],
                         gt_ego_fut_cmd=inp["gt_ego_fut_cmd"], image_wh=inp["image_wh"],
                         timestamp=inp["timestamp"], target_point=inp["target_point"],
                         rescale=True, return_loss=False)[0]["img_bbox"]

        boxes = out["boxes_3d"].cpu().numpy()
        scores = out["scores_3d"].cpu().numpy()
        labels = out["labels_3d"].cpu().numpy()
        m = scores > score_thr
        res = dict(boxes=boxes[m], scores=scores[m], labels=labels[m],
                   names=[DET_CLASSES[i] for i in labels[m]])
        if "instance_ids" in out:                       # temporal instance bank 의 추적 ID
            res["ids"] = out["instance_ids"].cpu().numpy()[m]
        if "vectors" in out:                            # map head: (점열[lidar xy], class, score)
            ms = np.asarray(out["scores"])
            res["map"] = [(np.asarray(v).reshape(-1, 2), int(lb), float(sc))
                          for v, lb, sc in zip(out["vectors"], out["labels"], ms) if sc > map_thr]
        # planning head 출력 (lidar 좌표, 6점). B2D agent 와 같은 키: 시간축 5Hz 속도궤적 / 공간축 2m 경로
        for k, name in (("plan_temp", "plan_speed_5hz"), ("plan_spat", "plan_spat_2m")):
            if name in out:
                res[k] = out[name].float().cpu().numpy().reshape(-1, 2)
        return res

    def _cpu_inputs(self, inp):
        """원본 경로: mmcv pipeline (PIL resize/crop, numpy normalize) + collate."""
        inp = collate([self.pipeline(inp)], samples_per_gpu=1)
        for k, v in inp.items():
            if isinstance(v, DataContainer):
                inp[k] = v.data[0]
            elif isinstance(v[0], DataContainer):
                inp[k] = v[0].data
            if isinstance(inp[k], torch.Tensor):
                inp[k] = inp[k].to(self.device)
        return inp

    def _gpu_inputs(self, inp):
        """경량 경로: ResizeCropFlipImage + NormalizeMultiviewImage + NuScenesSparse4DAdaptor 를 GPU 로 재현."""
        a = inp["aug_config"]
        (nW, nH), (x0, y0, x1, y1), r = a["resize_dims"], a["crop"], a["resize"]
        x = torch.from_numpy(np.stack(inp["img"])).to(self.device, non_blocking=True)  # N,H,W,3 uint8 BGR
        x = x.permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(nH, nW), mode="bicubic", align_corners=False, antialias=True)
        x = x.round_().clamp_(0, 255)[:, :, y0:y1, x0:x1]                    # PIL: uint8 반올림 후 crop
        if self._to_rgb:
            x = x[:, [2, 1, 0]]
        x = ((x - self._mean) / self._std).unsqueeze(0).contiguous()          # 1,N,3,fH,fW

        aug = np.eye(4)
        aug[0, 0] = aug[1, 1] = r
        aug[0, 2], aug[1, 2] = -x0, -y0
        proj = np.float32(np.stack([aug @ m for m in inp["lidar2img"]]))[None]
        l2g = inp["lidar2global"]
        dev = self.device
        return dict(
            img=x,
            img_metas=[dict(T_global=l2g, T_global_inv=np.linalg.inv(l2g),
                            timestamp=inp["timestamp"], scene_token=inp["scene_token"])],
            projection_mat=torch.from_numpy(proj).to(dev),
            image_wh=torch.tensor([[[x1 - x0, y1 - y0]] * len(CAMERA)], dtype=torch.float32, device=dev),
            gt_ego_fut_cmd=torch.from_numpy(inp["gt_ego_fut_cmd"])[None].to(dev),
            timestamp=torch.tensor([inp["timestamp"]], dtype=torch.float64, device=dev),
            target_point=torch.from_numpy(inp["target_point"])[None].to(dev),
        )
