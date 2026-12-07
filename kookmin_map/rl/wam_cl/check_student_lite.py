# student_lite.GpuPipe 가 원래 mmcv 전처리(학생 설정 inference_only_pipeline)와 같은 입력을 만드는지 + 시간. (sv 컨테이너, hipad venv)
#   PYTHONPATH=<WAM>:<WAM>/bench2drive/leaderboard /opt/hipad-venv/bin/python rl/wam_cl/check_student_lite.py
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, cv2
from mmcv import Config
from mmcv.parallel import DataContainer
from mmcv.parallel.collate import collate
R = "/workspace/sv/third_party/PseudoLanguage-WAM"
os.chdir(R)
cfg = Config.fromfile(f"{R}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py")
import importlib
if hasattr(cfg, "plugin") and cfg.plugin:
    importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
from mmdet.datasets.pipelines import Compose
import student_lite as SL
pipe = Compose([p for p in cfg.inference_only_pipeline if p["type"] not in ("LoadMultiViewImageFromFiles", "LoadMultiViewImageFromFilesInCeph")])
norm = next(p for p in pipe.transforms if type(p).__name__ == "NormalizeMultiviewImage")
G = SL.GpuPipe(dict(mean=norm.mean.tolist(), std=norm.std.tolist(), to_rgb=norm.to_rgb))
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
H, W = 900, 1600; fH, fW = cfg.data_aug_conf["final_dim"]
r = max(fH / H, fW / W); nW, nH = int(W * r), int(H * r); ch = int(nH) - fH; cw = int(max(0, nW - fW) / 2)
aug = dict(resize=r, resize_dims=(nW, nH), crop=(cw, ch, cw + fW, ch + fH), flip=False, rotate=0, rotate_3d=0)
rng = np.random.default_rng(0)
worst = 0
for k in range(4):
    raw = [cv2.imread(f"/workspace/sv/rl/teacher_lite/frames/{k:03d}/cur_{c}.jpg") for c in CAMS]
    raw = [np.ascontiguousarray(np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])) for im in raw]   # BGRA (CARLA)
    t0 = time.perf_counter(); seq = [cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB), [int(cv2.IMWRITE_JPEG_QUALITY), 20])[1], cv2.IMREAD_COLOR) for im in raw]; t_seq = 1000 * (time.perf_counter() - t0)
    t0 = time.perf_counter(); par = list(SL._POOL.map(SL._jpeg, raw)); t_par = 1000 * (time.perf_counter() - t0)
    assert all(np.array_equal(a, b) for a, b in zip(seq, par))
    imgs = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in seq]                                            # use_bgr_img
    l2i = [rng.normal(size=(4, 4)) for _ in CAMS]; l2g = np.eye(4); l2g[:3, 3] = rng.normal(size=3)
    def mk():
        return dict(img=[i.copy() for i in imgs], folder="", scene_token="", lidar2img=np.stack(l2i), lidar2cam=np.stack(l2i), frame_idx=0, timestamp=k * 0.05,
                    aug_config=aug, custom_status=np.zeros(6, np.float32), command=3, gt_ego_fut_cmd=np.eye(6, dtype=np.float32)[3],
                    target_point=np.float32([1.0, 20.0]), target_point_next=np.float32([1.0, 25.0]), l2g_r_mat=l2g[:3, :3], l2g_t=l2g[:3, 3], lidar2global=l2g,
                    image_wh=np.array([[fW, fH]] * 6, np.float32))
    t0 = time.perf_counter()
    a = collate([pipe(mk())], samples_per_gpu=1)
    for kk, v in a.items():
        if isinstance(v, DataContainer): a[kk] = v.data[0]
        elif isinstance(v[0], DataContainer): a[kk] = v[0].data
        if isinstance(a[kk], torch.Tensor): a[kk] = a[kk].cuda()
    torch.cuda.synchronize(); t_cpu = 1000 * (time.perf_counter() - t0)
    t0 = time.perf_counter(); b = G(mk()); t_gpu = 1000 * (time.perf_counter() - t0)
    d_img = (a["img"].float() - b["img"]).abs()
    px = d_img * torch.tensor(norm.std, device="cuda").view(1, 1, 3, 1, 1)   # 화소 단위 차
    res = dict(img_shape=(tuple(a["img"].shape), tuple(b["img"].shape)), px_max=float(px.max()), px_mean=float(px.mean()), px_gt1=float((px > 1.01).float().mean()),
               proj=float((a["projection_mat"].float() - b["projection_mat"]).abs().max()), wh=float((a["image_wh"].float() - b["image_wh"]).abs().max()),
               cmd=float((a["gt_ego_fut_cmd"].float() - b["gt_ego_fut_cmd"]).abs().max()), tp=float((a["target_point"].float() - b["target_point"]).abs().max()),
               ts=(a["timestamp"].tolist(), b["timestamp"].tolist()), metas=sorted(a["img_metas"][0].keys()) == sorted(b["img_metas"][0].keys()),
               Tg=float(np.abs(np.asarray(a["img_metas"][0]["T_global"]) - b["img_metas"][0]["T_global"]).max()),
               ms=dict(jpeg_seq=round(t_seq, 1), jpeg_par=round(t_par, 1), pre_cpu=round(t_cpu, 1), pre_gpu=round(t_gpu, 1)))
    print(k, res, flush=True)
