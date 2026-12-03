# 수정(2026-12-03): HUGSIM 렌더·FIFO 계약 확인용 자명 에이전트(새 파일) — 매 틱 직진 등속(3 m/s) 6×2 궤적을 보낸다.
import json
import os
import pickle
import sys
import time

import numpy as np

out = sys.argv[1]
obs_pipe, plan_pipe = os.path.join(out, "obs_pipe"), os.path.join(out, "plan_pipe")
for p in (obs_pipe, plan_pipe):
    if not os.path.exists(p):
        os.mkfifo(p)
log = open(os.path.join(out, "client_timing.jsonl"), "w")
step = 0
while True:
    w0 = time.perf_counter()
    with open(obs_pipe, "rb") as f:
        raw = f.read()
    msg = pickle.loads(raw)   # 로컬 FIFO(같은 기계의 HUGSIM 러너), 공식 계약
    if isinstance(msg, str) and msg == "Done":
        break
    obs, info = msg
    traj = np.stack([np.zeros(6), 3.0 * 0.5 * np.arange(1, 7)], 1)   # x 오른쪽 0, y 앞 1.5 m 간격
    with open(plan_pipe, "wb") as f:
        f.write(pickle.dumps(traj))
    log.write(json.dumps(dict(step=step, recv_ms=(time.perf_counter() - w0) * 1e3, bytes=len(raw),
                              cams=sorted(obs["rgb"].keys()), shape=list(obs["rgb"]["CAM_FRONT"].shape),
                              v=float(info["ego_velo"]), cmd=int(info["command"]))) + "\n")
    log.flush()
    step += 1
print("trivial done", step)
