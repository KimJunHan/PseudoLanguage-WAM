# 수정(2026-11-18): 새 파일 — B2D 폐쇄루프 온라인 교사 1 회 호출 시간·GPU 메모리 측정(CARLA 없이, 실제 B2D 영상 12 장).
#   폐쇄루프 에이전트와 같은 빌더(laq_teacher_builder_b2d.OnlineTeacherB2D, 캐시 _meta 대조, 복제 배치 = 캐시 batch)를 쓴다.
#   사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/verify_b2d/time_teacher_online_b2d_20261118.py --fold A --n 8 --out x.json
import argparse, json, os, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import numpy as np
from PIL import Image
import torch
import laq_teacher_builder_b2d as TB

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True, choices=["A", "B"])
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--clip", default="AccidentTwoWays_Town12_Route1102_Weather10")
ap.add_argument("--out", required=True)
ap.add_argument("--gen_batch", type=int, default=0, help="0 = 캐시 _meta batch(폐쇄루프 기본). 1 = 시간 비교용(캐시와 토큰 불일치, 폐쇄루프에 쓰지 말 것)")
a = ap.parse_args()
model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
t0 = time.time()
T = TB.OnlineTeacherB2D(model, a.fold, device="cuda", cache_root=os.path.join(REPO, "data", "bench2drive", "laq_cache"),
                       gen_batch=a.gen_batch or None)
load_s = time.time() - t0
cams = ["rgb_front", "rgb_front_left", "rgb_front_right", "rgb_back_left", "rgb_back", "rgb_back_right"]
cd = os.path.join(REPO, "data", "bench2drive", "v1", a.clip, "camera")
def imgs(f): return [Image.open(os.path.join(cd, c, f"{f:05d}.jpg")).convert("RGB") for c in cams]
recs = []
torch.cuda.reset_peak_memory_stats()
for i in range(a.n + 1):
    f = 10 + 10 * i
    prev, cur = imgs(f - 10), imgs(f)   # 10 Hz 데이터에서 0.5 s 전 = 5 프레임이지만 시간 측정에는 무관
    tick = dict(command=4, pos=np.array([0.0, 0.0]), target_xy=np.array([0.0, 30.0]), compass=0.0)
    torch.cuda.synchronize(); s = time.time()
    out = T(float(i) * 0.5, cams=cur, cams_prev=prev, prev_available=True, tick_data=tick, ego=(5.0, 0.0, 0.0))
    torch.cuda.synchronize(); dt = time.time() - s
    recs.append(dict(i=i, sec=round(dt, 3), L=int(out["qwen_hidden"].shape[1]), replica_gen_diff=out["teacher_info"]["replica_gen_diff"]))
    print(json.dumps(recs[-1]), flush=True)
secs = [r["sec"] for r in recs[1:]]   # 첫 호출(예열) 제외
res = dict(fold=a.fold, gen_batch=T.gen_batch, fwd_batch=T.fwd_batch, load_s=round(load_s, 1), n=len(secs),
           sec_mean=round(float(np.mean(secs)), 3), sec_min=min(secs), sec_max=max(secs), first_call_s=recs[0]["sec"],
           torch_peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
           torch_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2), calls=recs)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "calls"}), flush=True)
