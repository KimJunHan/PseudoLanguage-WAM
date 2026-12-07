# 고속 교사 서버 시험: 원 클라이언트(TeacherClientB2D)로 hello 대조 → 프레임마다 (직전 호출 흉내 1 회 + 실제 1 회) infer.
#   실제 호출의 정답 토큰을 HF 문법 기준(ref_bf16_g, 같은 프롬프트: 명령 4·목표점 (0,40)·자차 (speed,0,0))과 비교, 회신 은닉 형식 확인.
#   (sv 컨테이너) .venvs/teacher/bin/python rl/teacher_lite/test_server_fast.py --socket /tmp/laq_teacher_fast.sock
import argparse
import json
import os
import sys
import time

import numpy as np

TEAM = "/workspace/sv/third_party/PseudoLanguage-WAM/bench2drive/leaderboard/team_code"
sys.path.insert(0, TEAM)
import laq_teacher_client_b2d_20261118 as CL  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ap = argparse.ArgumentParser()
ap.add_argument("--socket", default="/tmp/laq_teacher_fast.sock")
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--ref", default="/workspace/sv/rl/teacher_lite/results_g/ref_bf16_g")
ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()

c = CL.TeacherClientB2D(a.socket, "A", a.model, expect=dict(layer=18, dtype="bf16", attn="sdpa", _require_cache_check=False))
print("[hello]", json.dumps({k: c.server_info.get(k) for k in ("engine", "compile", "gen_batch", "fwd_batch", "Ls", "D", "server_file")}))
meta = json.load(open(os.path.join(a.frames, "meta.json")))
L = sum(c.server_info["Ls"].values())
rows = []
for k in range(min(a.n, len(meta))):
    d = os.path.join(a.frames, f"{k:03d}")
    arr = lambda p: np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))  # noqa: E731
    prev = [arr(os.path.join(d, f"prev_{cc}.jpg")) for cc in CAMS]
    cur = [arr(os.path.join(d, f"cur_{cc}.jpg")) for cc in CAMS]
    ego = [float(meta[k]["speed"]), 0.0, 0.0]
    base = dict(op="infer", command=4, target_point=np.array([0.0, 40.0], np.float32), ego=ego, ego_line=None, prev_available=True,
                route="test")
    c._rpc(dict(base, sim_t=k - 0.5, imgs=prev + prev), timeout=600)        # 직전 호출 흉내(현재 = prev_k)
    t0 = time.time()
    rep = c._rpc(dict(base, sim_t=float(k), imgs=prev + cur), timeout=600)
    dt = time.time() - t0
    h = torch.from_numpy(np.ascontiguousarray(rep["qwen_hidden_bf16_as_i16"])).view(torch.bfloat16)
    gen = torch.tensor(rep["teacher_info"]["gen_ids"])
    row = dict(k=k, rpc_s=round(dt, 3), shape=list(h.shape), finite=bool(torch.isfinite(h.float()).all()),
               layout_ok=rep["teacher_info"]["layout_ok"], parse_ok=rep["teacher_info"]["parse_ok"],
               types=np.bincount(rep["qwen_type"]).tolist(), **{kk: rep["server"][kk] for kk in ("prep_s", "gen_s", "batch_s")})
    assert tuple(h.shape) == (L, c.server_info["D"])
    rp = os.path.join(a.ref, f"{k:03d}.pt")
    if os.path.exists(rp):
        r_ids = torch.load(rp, weights_only=False)["ids"][0, -547:]
        row["tok_match"] = round(float((gen == r_ids).float().mean()), 4)
    rows.append(row)
    print(json.dumps(row), flush=True)
st = c._rpc(dict(op="stats"), timeout=30)
print("[stats]", json.dumps({k: v for k, v in st.items() if k != "ok"}))
r1 = rows[1:] or rows
print("SUMMARY", json.dumps(dict(rpc_s=round(sum(r["rpc_s"] for r in r1) / len(r1), 3), prep_s=round(sum(r["prep_s"] for r in r1) / len(r1), 3),
                                 gen_s=round(sum(r["gen_s"] for r in r1) / len(r1), 3),
                                 tok_match=round(sum(r.get("tok_match", 0) for r in rows) / len(rows), 4),
                                 all_ok=all(r["layout_ok"] and r["finite"] for r in rows))))
c.close()
