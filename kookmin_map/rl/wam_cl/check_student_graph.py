# student_graph 검증: 폐쇄루프 기록(recorder.py) 입력을 그대로 다시 넣어
#   A = 원래(20 Hz 매 틱, 뱅크 2 개, eager)  B = 10 Hz(짝수 틱만, 뱅크 1 개, eager)  C = B + CUDA Graph(ClGraphStudent)
#   의 짝수 틱 계획 출력(plan_speed_5hz, plan_spat_2m)을 비교하고 호출당 시간을 잰다.
#   (sv 컨테이너) HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<WAM> /opt/hipad-venv/bin/python rl/wam_cl/check_student_graph.py <기록 폴더> [N]
import glob
import importlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = "/workspace/sv/third_party/PseudoLanguage-WAM"
REC = os.path.abspath(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
VARIANTS = (os.environ.get("VARIANTS") or "A,B,C").split(",")
os.chdir(R); sys.path.insert(0, R)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch113_compat  # noqa: E402,F401
from mmcv import Config  # noqa: E402
from mmcv.runner import load_checkpoint, wrap_fp16_model  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

CFG = f"{R}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "/workspace/sv/laq_ckpts/local_pc/b2d/student_grpo_full_s0/final_ema.pth"
cfg = Config.fromfile(CFG)
cfg.model.head.onedecoder_head.with_close_loop = True
if hasattr(cfg.model.head, "evaluate_bench2dive"):
    cfg.model.head.evaluate_bench2dive = False
importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
import student_graph as SG  # noqa: E402

PLAN = ("plan_speed_5hz", "plan_spat_2m")


def build():
    m = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(m)
    load_checkpoint(m, CKPT, map_location="cpu", logger=None)
    return m.cuda().eval()


ticks = sorted(glob.glob(os.path.join(REC, "tick_*.pt")))[:N]
qcache = {}


def load(p):
    d = torch.load(p)
    if d["q"] not in qcache:
        qcache.clear()
        qcache[d["q"]] = torch.load(os.path.join(REC, f"qwen_{d['q']:04d}.pt"))
    kw = dict(d["kwargs"])
    kw.update(qcache[d["q"]])
    for k, v in kw.items():
        if torch.is_tensor(v):
            kw[k] = v.cuda()
    kw.pop("rescale", None); kw.pop("return_loss", None)
    return d["k"], kw, d["out"]


def run(tag, model, every, od=None):
    outs, ms = {}, []
    with torch.no_grad():
        for i, p in enumerate(ticks):
            if i % every:
                continue
            k, kw, _ = load(p)
            torch.cuda.synchronize(); t = time.perf_counter()
            o = model(return_loss=False, rescale=True, **kw)
            torch.cuda.synchronize(); ms.append(1000 * (time.perf_counter() - t))
            if od is not None:
                od.run_step += every - 1          # 건너뛴 틱만큼 뱅크 번호 전진(뱅크 10 개 = 0.5 s 간격 유지)
            outs[k] = {n: o[0]["img_bbox"][n].detach().float().cpu() for n in PLAN}
    m = np.array(ms[3:])
    print(json.dumps(dict(tag=tag, calls=len(ms), ms_med=round(float(np.median(m)), 1), ms_p90=round(float(np.percentile(m, 90)), 1),
                          first_ms=[round(x, 1) for x in ms[:3]])), flush=True)
    return outs


def cmp(a, b, name):
    ks = sorted(set(a) & set(b))
    d = {n: np.array([float((a[k][n] - b[k][n]).abs().max()) for k in ks]) for n in PLAN}
    same = [all(torch.equal(a[k][n], b[k][n]) for n in PLAN) for k in ks]
    first = next((k for k, s_ in zip(ks, same) if not s_), None)
    print(json.dumps(dict(cmp=name, frames=len(ks), bit_equal_frames=int(sum(same)), first_diff_k=first,
                          max_abs_m={n: round(float(v.max()), 4) for n, v in d.items()},
                          median_abs_m={n: round(float(np.median(v)), 4) for n, v in d.items()},
                          frames_over_0p5m=int(sum((d[PLAN[0]] > 0.5) | (d[PLAN[1]] > 0.5))))), flush=True)
    return d


res = {}
if "A" in VARIANTS:
    res["A"] = run("A_20Hz_eager", build(), 1)
    torch.cuda.empty_cache()
EVERY = int(os.environ.get("EVERY", "2"))
for v in ("B", "B2"):
    if v in VARIANTS:
        mb = build()
        res[v] = run(f"{v}_{20 // EVERY}Hz_eager", mb, EVERY, mb.head.onedecoder_head)
        del mb; torch.cuda.empty_cache()
if "C" in VARIANTS:
    gs = SG.ClGraphStudent(build(), period=EVERY, plan_only=os.environ.get("PLAN_ONLY") == "1")
    res["C"] = run(f"C_{20 // EVERY}Hz_graph", gs, EVERY)
    if getattr(gs, "tparts", None):
        print(json.dumps({k: round(float(np.median(v)), 2) for k, v in gs.tparts.items()}), flush=True)
if "A" in res and "B" in res:
    cmp(res["A"], res["B"], "A(추론 틱) vs B")
if "A" in res and "C" in res:
    cmp(res["A"], res["C"], "A(추론 틱) vs C")
if "B" in res and "B2" in res:
    cmp(res["B"], res["B2"], "B vs B2 (같은 판 두 번)")
if "B" in res and "C" in res:
    cmp(res["B"], res["C"], "B vs C")
