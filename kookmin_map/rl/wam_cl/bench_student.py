# 학생(LaQ-AD GRPO full_s0 EMA) 단독 순전파 시간·하위 모듈 분해 + 학습 없는 경량화 후보 측정. CARLA 없이, 교사 출력은 같은 모양의 난수.
#   (sv 컨테이너, hipad venv) CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<WAM> /opt/hipad-venv/bin/python rl/wam_cl/bench_student.py
import importlib
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = "/workspace/sv/third_party/PseudoLanguage-WAM"
os.chdir(R); sys.path.insert(0, R)
import numpy as np, torch, cv2  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

CFG = f"{R}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "/workspace/sv/laq_ckpts/local_pc/b2d/student_grpo_full_s0/final_ema.pth"
cfg = Config.fromfile(CFG)
cfg.model.head.onedecoder_head.with_close_loop = True
if hasattr(cfg.model.head, "evaluate_bench2dive"):
    cfg.model.head.evaluate_bench2dive = False
importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
from mmdet.datasets.pipelines import Compose  # noqa: E402
import student_lite as SL  # noqa: E402
import torch113_compat  # noqa: E402,F401

model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
FP16 = cfg.get("fp16", None) is not None
if FP16:
    from mmcv.runner import wrap_fp16_model
    wrap_fp16_model(model)
print("fp16 cfg", cfg.get("fp16", None), "neck_dtype", getattr(model, "neck_dtype", None), flush=True)
load_checkpoint(model, CKPT, map_location="cpu")
model.cuda().eval()
pipe = Compose([p for p in cfg.inference_only_pipeline if p["type"] not in ("LoadMultiViewImageFromFiles", "LoadMultiViewImageFromFilesInCeph")])
norm = next(p for p in pipe.transforms if type(p).__name__ == "NormalizeMultiviewImage")
G = SL.GpuPipe(dict(mean=norm.mean.tolist(), std=norm.std.tolist(), to_rgb=norm.to_rgb))
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
H, W = 900, 1600; fH, fW = cfg.data_aug_conf["final_dim"]
r = max(fH / H, fW / W); nW, nH = int(W * r), int(H * r); ch = int(nH) - fH; cw = int(max(0, nW - fW) / 2)
aug = dict(resize=r, resize_dims=(nW, nH), crop=(cw, ch, cw + fW, ch + fH), flip=False, rotate=0, rotate_3d=0)
sys.path.insert(0, "/workspace/sv")
import calib as C  # noqa: E402
_CB = C.build()
L2I = np.stack([_CB["lidar2img"][c] for c in CAMS]); L2C = np.stack([_CB["lidar2cam"][c] for c in CAMS])
L = int(os.environ.get("QWEN_L", "2369"))
g = torch.Generator(device="cuda").manual_seed(0)
qh = (torch.randn(1, L, 1536, device="cuda", generator=g) * 2).to(torch.bfloat16)
qm = torch.ones(1, L, dtype=torch.uint8, device="cuda")
qt = torch.randint(0, 7, (1, L), device="cuda", generator=g)


def inp(k):
    raw = [cv2.imread(f"/workspace/sv/rl/teacher_lite/frames/{k % 6:03d}/cur_{c}.jpg") for c in CAMS]
    l2i = L2I
    l2g = np.eye(4); l2g[0, 3] = 0.5 * k
    d = dict(img=raw, folder="", scene_token="s", lidar2img=l2i, lidar2cam=L2C, frame_idx=k, timestamp=k * 0.05, aug_config=aug,
             custom_status=np.zeros(6, np.float32), command=3, gt_ego_fut_cmd=np.eye(6, dtype=np.float32)[3],
             target_point=np.float32([1.0, 20.0]), target_point_next=np.float32([1.0, 25.0]), l2g_r_mat=l2g[:3, :3], l2g_t=l2g[:3, 3],
             lidar2global=l2g, image_wh=np.array([[fW, fH]] * 6, np.float32))
    b = G(d); b.pop(SL._MARK)
    b.update(qwen_hidden=qh[:, None], qwen_mask=qm[:, None], qwen_type=qt[:, None], ego_input=torch.tensor([[5.0, 0.0, 0.0, 0.0]], device="cuda"))
    return b


rec = {}


def hook_modules(m):
    hs = []
    def pre(name):
        def f(mod, a):
            torch.cuda.synchronize(); rec.setdefault(name, []).append(-time.perf_counter())
        return f
    def post(name):
        def f(mod, a, o):
            torch.cuda.synchronize(); rec[name][-1] += time.perf_counter()
        return f
    targets = [("backbone", m.img_backbone), ("neck", m.img_neck)]
    if m.depth_branch is not None:
        targets.append(("depth", m.depth_branch))
    head = m.head
    for n, c in head.named_children():
        targets.append((f"head.{n}", c))
        for n2, c2 in c.named_children():
            targets.append((f"head.{n}.{n2}", c2))
    for n, c in m.named_children():
        if n not in ("img_backbone", "img_neck", "depth_branch", "head"):
            targets.append((n, c))
    for n, c in targets:
        hs += [c.register_forward_pre_hook(pre(n)), c.register_forward_hook(post(n))]
    return hs


def run(n, warm=3, tag="", prof=False):
    outs, ts = [], []
    hs = hook_modules(model) if prof else []
    rec.clear()
    with torch.no_grad():
        for k in range(warm + n):
            b = inp(k)
            torch.cuda.synchronize(); t = time.perf_counter()
            o = model(return_loss=False, rescale=True, **b)
            torch.cuda.synchronize(); dt = 1000 * (time.perf_counter() - t)
            if k >= warm:
                ts.append(dt); outs.append(o)
    for h in hs: h.remove()
    res = dict(tag=tag, ms_med=round(float(np.median(ts)), 1), ms_min=round(float(np.min(ts)), 1))
    if prof:
        res["parts"] = {k: round(1000 * float(np.median(v[warm:])), 1) for k, v in rec.items() if len(v) > warm}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return outs, res


if __name__ == "__main__":
    o, r0 = run(10, tag="fp32", prof=True)
    print(type(o[0]), (o[0][0].keys() if isinstance(o[0], list) and isinstance(o[0][0], dict) else ""))
    o2, r1 = run(10, tag="fp32_noprof")


def profile_ops(n=3):
    from torch.profiler import profile, ProfilerActivity
    with torch.no_grad():
        for k in range(3):
            model(return_loss=False, rescale=True, **inp(k))
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for k in range(n):
                model(return_loss=False, rescale=True, **inp(k))
            torch.cuda.synchronize()
    ka = p.key_averages()
    print(ka.table(sort_by="cuda_time_total", row_limit=25))
    tot_cuda = sum(e.self_cuda_time_total for e in ka) / n / 1000
    tot_cpu = sum(e.self_cpu_time_total for e in ka) / n / 1000
    print(f"cuda self total per fwd {tot_cuda:.1f} ms, cpu self total per fwd {tot_cpu:.1f} ms, n_kernels {sum(e.count for e in ka if e.self_cuda_time_total>0)//n}")


if os.environ.get("PROF_OPS"):
    profile_ops()


def sync_points():
    import warnings, traceback, collections
    cnt = collections.Counter()
    with torch.no_grad():
        model(return_loss=False, rescale=True, **inp(0))
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode(1)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model(return_loss=False, rescale=True, **inp(1))
        torch.cuda.set_sync_debug_mode(0)
    for x in w:
        if "synchroniz" in str(x.message):
            cnt[f"{os.path.relpath(x.filename, R) if x.filename.startswith(R) else x.filename}:{x.lineno}"] += 1
    print("sync total", sum(cnt.values()))
    for k, v in cnt.most_common(40):
        print(v, k)


if os.environ.get("SYNC"):
    sync_points()
if os.environ.get("TF32"):
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    run(10, tag="tf32+bench")
