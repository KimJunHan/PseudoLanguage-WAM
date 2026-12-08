# 교사·학생 동시 실행 시간(GPU1 하나, 프로세스 둘 = 폐쇄루프 배치와 같음). 20 Hz 틱 순서대로:
#   10 틱(0.5 s)마다 교사 문맥 요청(joint_teacher.py, 동기 = 폐쇄루프 'fresh' 와 같음) → 학생 추론 틱이면 JPEG(q20) 왕복 6 장 + GPU 전처리 + 학생.
#   학생 입력은 폐쇄루프 기록(recorder.py)의 텐서, JPEG·전처리는 같은 크기(1600×900) 영상으로 실제 수행(시간용).
#   출력: 틱당 ms(평균·중앙·최대), 교사/학생 몫, 실시간 배율(평균/50 ms).
#   (sv 컨테이너) HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<WAM> /opt/hipad-venv/bin/python rl/wam_cl/bench_joint.py <기록> --hz 4 --quant lm8nd
import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("rec")
ap.add_argument("--hz", type=int, default=10)
ap.add_argument("--graph", type=int, default=1)
ap.add_argument("--quant", default="lm8nd")
ap.add_argument("--reduce", type=float, default=0.0)
ap.add_argument("--vis_compile", type=int, default=1)
ap.add_argument("--teacher", type=int, default=1, help="0 = 교사 없이 학생만")
ap.add_argument("--ticks", type=int, default=200)
ap.add_argument("--out", default="/workspace/sv/rl/wam_cl/runs/joint_bench.jsonl")
a = ap.parse_args()
REC = os.path.abspath(a.rec)
sys.argv = [sys.argv[0], REC]
os.environ["VARIANTS"] = "none"
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_student_graph.py")).read().split("res = {}")[0])
import cv2  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402
import student_lite as SLt  # noqa: E402

P = 20 // a.hz
model = build()
stu = SG.ClGraphStudent(model, period=P, plan_only=True) if a.graph else model
od = model.head.onedecoder_head
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
raw = [np.ascontiguousarray(np.dstack([im, np.full(im.shape[:2], 255, np.uint8)]))
       for im in (cv2.imread(f"/workspace/sv/rl/teacher_lite/frames/000/cur_{c}.jpg") for c in CAMS)]
norm = dict(mean=[103.53, 116.28, 123.675], std=[57.375, 57.12, 58.395], to_rgb=False)
G = SLt.GpuPipe(norm)
fH, fW = cfg.data_aug_conf["final_dim"]
r_ = max(fH / 900, fW / 1600); nW, nH = int(1600 * r_), int(900 * r_)
aug = dict(resize=r_, resize_dims=(nW, nH), crop=(int(max(0, nW - fW) / 2), nH - fH, int(max(0, nW - fW) / 2) + fW, nH), flip=False, rotate=0, rotate_3d=0)

tp = None
if a.teacher:
    sock = f"/tmp/joint_{os.getpid()}.sock"
    tp = subprocess.Popen(["/workspace/sv/.venvs/teacher/bin/python", "/workspace/sv/rl/teacher_lite/joint_teacher.py", "--socket", sock,
                           "--quant", a.quant, "--reduce", str(a.reduce), "--vis_compile", str(a.vis_compile)], stdout=sys.stdout, stderr=subprocess.DEVNULL)
    for _ in range(3600):
        if os.path.exists(sock):
            break
        time.sleep(1)
    time.sleep(1)
    conn = Client(sock, family="AF_UNIX")

rows = []
with torch.no_grad():
    for i in range(min(a.ticks, len(ticks))):
        k, kw, _ = load(ticks[i])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        t_teacher = 0.0
        if a.teacher and i % 10 == 0:
            conn.send(i); rep = conn.recv(); t_teacher = 1000 * (time.perf_counter() - t0); last_rep = rep
        t1 = time.perf_counter()
        if i % P == 0:
            imgs = list(SLt._POOL.map(SLt._jpeg, raw))
            l2i = np.stack([np.eye(4)] * 6)
            G(dict(img=[cv2.cvtColor(x, cv2.COLOR_RGB2BGR) for x in imgs], aug_config=aug, lidar2img=l2i, lidar2global=np.eye(4), timestamp=0.0,
                   scene_token="", gt_ego_fut_cmd=np.zeros(6, np.float32), target_point=np.zeros(2, np.float32)))
            t2 = time.perf_counter()
            stu(return_loss=False, rescale=True, **kw)
            if not a.graph:
                od.run_step += P - 1
            torch.cuda.synchronize()
        else:
            t2 = time.perf_counter()
        t3 = time.perf_counter()
        rows.append(dict(i=i, teacher=t_teacher, pre=1000 * (t2 - t1), student=1000 * (t3 - t2), total=1000 * (t3 - t0)))
if a.teacher:
    conn.send("stop"); tp.wait(timeout=120)
R = rows[20:]                                           # 앞 1 s(슬롯 첫 프레임 eager·예열) 제외
tot = np.array([r["total"] for r in R])
res = dict(hz=a.hz, graph=a.graph, teacher=a.teacher, quant=a.quant if a.teacher else None, reduce=a.reduce, vis_compile=a.vis_compile, ticks=len(R),
           avg_ms=round(float(tot.mean()), 1), p50_ms=round(float(np.median(tot)), 1), max_ms=round(float(tot.max()), 1),
           teacher_ms_per_tick=round(float(np.mean([r["teacher"] for r in R])), 1),
           teacher_ms_per_call=round(float(np.mean([r["teacher"] for r in R if r["teacher"] > 0])), 1) if a.teacher else 0.0,
           pre_ms_per_tick=round(float(np.mean([r["pre"] for r in R])), 1), student_ms_per_tick=round(float(np.mean([r["student"] for r in R])), 1),
           student_ms_per_call=round(float(np.mean([r["student"] for r in R if r["i"] % P == 0])), 1),
           realtime_x=round(float(tot.mean()) / 50.0, 2))
if a.teacher:
    res["teacher_vis_hit_miss"] = (last_rep["vis_hit"], last_rep["vis_miss"])
print("JOINT", json.dumps(res), flush=True)
with open(a.out, "a") as f:
    f.write(json.dumps(res) + "\n")
