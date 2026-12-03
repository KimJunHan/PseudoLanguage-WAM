# 수정(2026-12-03): HUGSIM 폐쇄루프 타당성 검사 — 새 파일(기존 소스 수정 없음).
"""HUGSIM AD 클라이언트: obs_pipe 에서 (obs, info) 를 받아 학생(LaQ-AD nuScenes 배포 모델)으로 계획하고
plan_pipe 로 6×2 궤적(라이다 좌표 +x 오른쪽 +y 앞, 0.5 s 간격 누적 위치 = UniAD sdc_traj 와 같은 규약)을 돌려준다.
HUGSIM 공식 클라이언트(UniAD_SIM tools/closeloop/e2e.py, dataparser.py)와 같은 FIFO·pickle 계약.

학생 입력은 nuScenes 데이터셋 get_data_info → test_pipeline 과 같은 키를 렌더 프레임으로 만든다:
  img          : 6 캠(학습 순서 CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT), 800x450 렌더 → 1600x900 확대
                 (HUGSIM 장면은 nuScenes 영상 2 배 축소로 학습 — 공식 UniAD 클라이언트와 같은 처리), BGR float32
  lidar2img    : K(1600x900 기준 = HUGSIM K × 2) @ l2c (HUGSIM nuscenes_camera.yaml 의 nuScenes 라이다→카메라)
  lidar2global : ego(=전방 카메라 c2w, cam_rect 포함) @ l2c_front  → 시간 메모리 정렬용(상대 변환만 쓰임)
  timestamp    : 시뮬레이션 시각(s), 4 Hz (학습은 2 Hz 키프레임 — 불일치, 문서에 기록)
  gt_ego_fut_cmd : HUGSIM command(0 오른쪽, 1 왼쪽, 2 직진) one-hot — nuScenes 변환기와 같은 순서
교사: --teacher on 이면 OnlineTeacherNusc 를 --teacher_period 틱마다(기본 2 = 0.5 s = 학습 캐시 2 Hz) 새로 돌리고 사이 틱은
  직전 출력을 쓴다(B2D 폐쇄루프 TeacherRefreshScheduler 와 같은 규칙). 교사 이전 프레임 = 0.5 s 전(2 틱 전) 렌더.
  --teacher zeros 는 시간 비교용 대조(학생에 0 은닉, 같은 모양) — 정보 없는 입력이므로 주행 품질 비교용이 아니다.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
for p in (REPO, REPO / "tools", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402

_orig_load = torch.load


def _load_compat(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)


torch.load = _load_compat

STUDENT_CAMS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
DEF_CFG = "results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_sft_mcmc.py"
DEF_CKPT = "results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth"
# 배포 nuScenes 선택(splat 재채점) — results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel/cfg_options.txt
DEF_OPTS = {"model.head.onedecoder_head.plan_decoder.rescore_mode": "splat",
            "model.head.onedecoder_head.plan_decoder.splat_sigma_v": 0.0,
            "model.head.onedecoder_head.plan_decoder.splat_penalty": 1.0}


def rt2pose(r, t):
    from scipy.spatial.transform import Rotation as SCR
    P = np.eye(4)
    P[:3, :3] = SCR.from_euler("XYZ", r).as_matrix()
    P[:3, 3] = t
    return P


def K_of(intr, scale=2.0):
    import math
    fx = intr["W"] / (2 * math.tan(intr["fovx"] / 2))
    fy = intr["H"] / (2 * math.tan(intr["fovy"] / 2))
    K = np.eye(4)
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = fx * scale, fy * scale, intr["cx"] * scale, intr["cy"] * scale
    return K


class Student:
    def __init__(self, config, ckpt, opts):
        import importlib
        from mmcv import Config
        from mmcv.parallel import MMDataParallel
        from mmcv.runner import load_checkpoint, wrap_fp16_model
        from mmdet.models import build_detector
        from mmdet.datasets.builder import PIPELINES
        from mmcv.utils import build_from_cfg
        cfg = Config.fromfile(config)
        cfg.merge_from_dict(opts)
        if cfg.get("plugin", False):
            d = os.path.dirname(cfg.plugin_dir) if hasattr(cfg, "plugin_dir") else os.path.dirname(config)
            importlib.import_module(".".join(d.split("/")))
        torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))
        cfg.model.pretrained = None
        cfg.model.train_cfg = None
        model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
        if cfg.get("fp16", None) is not None:
            wrap_fp16_model(model)
        load_checkpoint(model, ckpt, map_location="cpu")
        self.model = MMDataParallel(model, device_ids=[0]).eval()
        tp = {t["type"]: t for t in cfg.data.test.pipeline}
        # 테스트 파이프라인 중 영상·투영·교사 입력에 관계된 변환만(GT 필터는 렌더 입력에 GT 가 없어 쓰지 않는다)
        self.t_resize = build_from_cfg(tp["ResizeCropFlipImage"], PIPELINES)
        self.t_norm = build_from_cfg(tp["NormalizeMultiviewImage"], PIPELINES)
        self.t_adapt = build_from_cfg(tp["NuScenesSparse4DAdaptor"], PIPELINES)
        col = dict(tp["Collect"])
        col["keys"] = [k for k in col["keys"] if k not in ("gt_bboxes_3d", "gt_labels_3d")]
        self.t_collect = build_from_cfg(col, PIPELINES)
        a = cfg.data.test.data_aug_conf
        H, W = a["H"], a["W"]
        fH, fW = a["final_dim"]
        resize = max(fH / H, fW / W)
        newW, newH = int(W * resize), int(H * resize)
        crop_h = int((1 - np.mean(a["bot_pct_lim"])) * newH) - fH
        crop_w = int(max(0, newW - fW) / 2)
        self.aug = dict(resize=resize, resize_dims=(newW, newH), crop=(crop_w, crop_h, crop_w + fW, crop_h + fH),
                        flip=False, rotate=0.0, rotate_3d=0.0)   # dataset.get_augmentation(test_mode) 와 같은 식

    def build_input(self, obs, info, step, qwen):
        import cv2
        from mmcv.parallel import DataContainer as DC, collate
        cp = info["cam_params"]
        imgs, l2i, intr = [], [], []
        for cam in STUDENT_CAMS:
            im = cv2.resize(obs["rgb"][cam], (1600, 900), interpolation=cv2.INTER_LINEAR)
            imgs.append(cv2.cvtColor(im, cv2.COLOR_RGB2BGR).astype(np.float32))   # mmcv.imread 와 같은 BGR
            K = K_of(cp[cam]["intrinsic"])
            l2i.append(K @ cp[cam]["l2c"])
            intr.append(K.copy())
        ego = rt2pose(info["ego_rot"], info["ego_pos"])
        rect = info["_cam_rect"]
        lidar2global = ego @ rect @ np.linalg.inv(cp["CAM_FRONT"]["l2c"])
        cmd = np.zeros(3, np.float32)
        cmd[int(info["command"])] = 1.0
        d = dict(token=f"hugsim_{step:05d}", frame_token=f"hugsim_{step:05d}", scene_token="hugsim",
                 timestamp=float(info["timestamp"]), lidar2global=lidar2global, img=imgs,
                 img_shape=(900, 1600, 3, 6), ori_shape=(900, 1600, 3, 6), pad_shape=(900, 1600, 3, 6),
                 scale_factor=1.0, lidar2img=l2i, cam_intrinsic=intr, aug_config=self.aug,
                 ego_status=np.zeros(10, np.float32), gt_ego_fut_cmd=cmd)
        # ego_status 는 학생 입력이 아니다(unified_decoder 손실 정답 전용) — Collect 키 형식만 맞춘다.
        d = self.t_resize(d)
        d = self.t_norm(d)
        h, m, t = qwen
        d["qwen_hidden"] = DC(h, stack=True, pad_dims=None)
        d["qwen_mask"] = DC(m, stack=True, pad_dims=None)
        d["qwen_type"] = DC(t, stack=True, pad_dims=None)
        d = self.t_adapt(d)
        d = self.t_collect(d)
        return collate([d], samples_per_gpu=1)

    @torch.no_grad()
    def plan(self, data):
        res = self.model(return_loss=False, rescale=True, **data)
        b = res[0]["img_bbox"]
        return np.asarray(b["plan_temp_2hz"].cpu().numpy(), np.float64), b


def lidar_pose(info):
    """수정(2026-12-03): build_input 과 같은 lidar2global(= ego @ cam_rect @ l2c_front⁻¹)."""
    return rt2pose(info["ego_rot"], info["ego_pos"]) @ np.asarray(info["_cam_rect"]) @ np.linalg.inv(
        np.asarray(info["cam_params"]["CAM_FRONT"]["l2c"]))


def shift_plan(traj, L_prev, L_cur, dt, step_s=0.5):
    """수정(2026-12-03): 직전 계획(직전 라이다 좌표, 0.5 s 간격 6 점)을 dt 초 뒤 시점 기준으로 다시 표집해 현재 라이다 좌표로 옮긴다.
    시각 0 = 원점을 앞에 붙여 선형 보간, 3 s 뒤는 마지막 구간 속도로 외삽."""
    T = len(traj)
    t_src = np.arange(0, T + 1) * step_s
    P = np.vstack([np.zeros((1, 2)), traj])
    t_q = np.arange(1, T + 1) * step_s + dt
    q = np.stack([np.interp(t_q, t_src, P[:, k]) for k in range(2)], 1)
    over = t_q > t_src[-1]
    if over.any():
        v = (P[-1] - P[-2]) / step_s
        q[over] = P[-1] + v * (t_q[over] - t_src[-1])[:, None]
    homo = np.concatenate([q, np.zeros((T, 1)), np.ones((T, 1))], 1).T
    cur = (np.linalg.inv(L_cur) @ L_prev @ homo).T
    return cur[:, :2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--teacher", default="on", choices=["on", "zeros"])
    ap.add_argument("--teacher_engine", default="fast", choices=["fast", "hf"])
    ap.add_argument("--teacher_period", type=int, default=2)
    ap.add_argument("--config", default=DEF_CFG)
    ap.add_argument("--ckpt", default=DEF_CKPT)
    # 수정(2026-12-03): 자차 속도 지름길 수정 체크포인트 적재용 — cfg_options 를 JSON 으로 덮어쓴다(기본 = 배포 splat 선택)
    ap.add_argument("--opts", default=None, help="JSON dict, DEF_OPTS 대신 쓸 cfg_options")
    # 수정(2026-12-03): 학습 2 Hz 와 맞추는 선택지 — 학생을 student_period 틱마다만 돌리고 사이 틱은 직전 계획을 시간 0.25 s 씩 밀어
    #   현재 라이다 좌표로 옮겨 보낸다(1 = 종전, 매 틱 4 Hz). 평가 프로토콜 정합 옵션이며 기본값은 종전과 같다.
    ap.add_argument("--student_period", type=int, default=1)
    # 수정(2026-12-03): 진단 전용 — 교사 프롬프트 자차 줄을 'unavailable' 로(교사 SFT 문장). 보고용 설정이 아니다.
    ap.add_argument("--ego_prompt", default="current", choices=["current", "unavailable"])
    a = ap.parse_args()
    out = Path(a.output)
    log = open(out / "client_timing.jsonl", "w")
    t0 = time.time()
    st = Student(a.config, a.ckpt, json.loads(a.opts) if a.opts else DEF_OPTS)  # 수정(2026-12-03): --opts
    t_student_load = time.time() - t0
    teacher = None
    if a.teacher == "on":
        from online_teacher_nusc import OnlineTeacherNusc, ego_values
        teacher = OnlineTeacherNusc(engine=a.teacher_engine, frame_dir=out / "teacher_frames")
    print(f"[client] student load {t_student_load:.1f}s teacher={a.teacher}/{a.teacher_engine} period={a.teacher_period}",
          flush=True)
    L_TOT = 1832 + 168 + 40 + 240 + 68 + 13 + 8   # laq_cache 7 폴더 길이(context..action)
    zeros = (torch.zeros(1, L_TOT, 1536, dtype=torch.bfloat16), torch.ones(1, L_TOT, dtype=torch.uint8),
             torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in
                        enumerate((1832, 168, 40, 240, 68, 13, 8))])[None])
    obs_pipe, plan_pipe = out / "obs_pipe", out / "plan_pipe"
    for p in (obs_pipe, plan_pipe):
        if not p.exists():
            os.mkfifo(p)
    print("Ready for recieving", flush=True)
    step, cur_q, frame_paths, teacher_texts = 0, None, {}, []
    prev_plan, prev_L, prev_step = None, None, 0   # 수정(2026-12-03): --student_period 계획 재사용 상태
    from scipy.spatial.transform import Rotation as SCR  # noqa: F401
    while True:
        w0 = time.perf_counter()
        with open(obs_pipe, "rb") as f:
            raw = f.read()
        w1 = time.perf_counter()
        # pickle: HUGSIM 공식 FIFO 계약(같은 기계의 우리 HUGSIM 러너 프로세스가 쓰는 로컬 FIFO, 외부 입력 아님)
        msg = pickle.loads(raw)
        if isinstance(msg, str) and msg == "Done":
            break
        obs, info = msg
        info["_cam_rect"] = np.asarray(info.get("cam_rect", np.eye(4)))
        tm = dict(step=step, sim_t=float(info["timestamp"]), recv_wait_ms=(w1 - w0) * 1e3,
                  unpickle_ms=(time.perf_counter() - w1) * 1e3, bytes=len(raw))
        torch.cuda.synchronize()
        t_a = time.perf_counter()
        if teacher is not None:
            t_s = time.perf_counter()
            frame_paths[step] = teacher.save_frame(step, obs["rgb"])
            tm["frame_save_ms"] = (time.perf_counter() - t_s) * 1e3
            if step % a.teacher_period == 0 or cur_q is None:
                prev = frame_paths.get(step - a.teacher_period)
                v, acc, w = ego_values(info)
                rec = teacher.make_record(step, frame_paths[step], prev, int(info["command"]),
                                          None if a.ego_prompt == "unavailable" else (v, acc, w))  # 수정(2026-12-03): 진단 옵션
                hs, gen, ttm = teacher(rec)
                cur_q = teacher.to_student(hs)
                tm["teacher"] = {k: v for k, v in ttm.items() if k not in ("per_pos", "segments")}
                tm["teacher_fresh"] = True
                teacher_texts.append(dict(step=step, ego_line=rec["prompt_parts"]["ego"],
                                          command=rec["prompt_parts"]["command"], answer=teacher.decode_text(gen)))
            else:
                tm["teacher_fresh"] = False
            q = cur_q
        else:
            q = zeros
        torch.cuda.synchronize()
        t_b = time.perf_counter()
        L_cur = lidar_pose(info)
        if step % a.student_period == 0 or prev_plan is None:   # 수정(2026-12-03): --student_period
            data = st.build_input(obs, info, step, q)
            t_c = time.perf_counter()
            traj, b = st.plan(data)
            prev_plan, prev_L, prev_step = traj, L_cur, step
            tm["student_fresh"] = True
        else:
            t_c = time.perf_counter()
            traj = shift_plan(prev_plan, prev_L, L_cur, 0.25 * (step - prev_step))
            tm["student_fresh"] = False
        torch.cuda.synchronize()
        t_d = time.perf_counter()
        with open(plan_pipe, "wb") as f:
            f.write(pickle.dumps(traj))
        tm.update(teacher_total_ms=(t_b - t_a) * 1e3, student_prep_ms=(t_c - t_b) * 1e3,
                  student_fwd_ms=(t_d - t_c) * 1e3, client_total_ms=(t_d - t_a) * 1e3,
                  gpu_max_alloc_gb=torch.cuda.max_memory_allocated() / 2**30,
                  gpu_max_reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
                  plan=np.round(traj, 3).tolist(), command=int(info["command"]), ego_velo=float(info["ego_velo"]))
        log.write(json.dumps(tm) + "\n")
        log.flush()
        print(f"[client] step {step} t={info['timestamp']:.2f} teacher {tm['teacher_total_ms']:.0f}ms "
              f"student {tm['student_fwd_ms']:.0f}ms v={info['ego_velo']:.2f} cmd={info['command']} "
              f"plan_end=({traj[-1, 0]:.1f},{traj[-1, 1]:.1f})", flush=True)
        step += 1
    if teacher_texts:
        with open(out / "teacher_answers.jsonl", "w") as f:
            for e in teacher_texts:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"[client] done {step} steps", flush=True)


if __name__ == "__main__":
    main()
