# 수정(2026-11-26): 새 파일 — 토크나이저 잠금 수정판 서버(laq_teacher_server_b2d_20261126)가 옛 서버(…_20261118)와 같은 요청에
#   비트 단위로 같은 교사 출력을 내는지 GPU 에서 확인한다. 모델은 한 번만 적재(수정판 클래스 = 실제 __init__)하고,
#   같은 인스턴스에 옛 클래스의 infer_batch 를 그대로 불러 코드 경로만 바꿔 비교한다(가중치·커널 조건 동일).
#   시험:
#     full16   서로 다른 val 표본 16 행 한 배치: 생성 토큰 547·qwen_hidden(bf16 전체)·mask·type·7 폴더 은닉 torch.equal
#     part5    5 행(+ 행 0 복제 11, 서버 기본) 같은 비교
#     socket   수정판 TeacherServer 를 실제 소켓으로 띄우고 요청 3 개(실제 영상 uint8 + 명령·목표점·자차)를 보내 받은
#              qwen_hidden(int16 비트)·gen_ids 를, 옛 prepare+infer_batch 로 같은 요청을 1 행씩 계산한 것과 비교
#   사용: CUDA_VISIBLE_DEVICES=2 python tools/verify_b2d/test_teacher_server_fix_identity_b2d_20261126.py --fold A --out x.json
import argparse
import collections
import json
import os
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import laq_teacher_builder_b2d as TB  # noqa: E402
import laq_teacher_server_b2d_20261118 as OLD  # noqa: E402
import laq_teacher_server_b2d_20261126 as NEW  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True, choices=["A", "B"])
ap.add_argument("--cache_root", default=os.path.join(REPO, "data", "bench2drive", "laq_cache"))
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(4)
RES = dict(fold=a.fold, checks=[])


def check(name, ok, detail=None):
    RES["checks"].append(dict(name=name, ok=bool(ok), detail=detail))
    print(f"[{'OK' if ok else 'FAIL'}] {name} {detail if detail is not None else ''}", flush=True)


def same_rows(name, ra, rb):
    bad = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        d = dict(gen=x["teacher_info"]["gen_ids"] == y["teacher_info"]["gen_ids"],
                 hidden=torch.equal(x["qwen_hidden"], y["qwen_hidden"]),
                 mask=torch.equal(x["qwen_mask"], y["qwen_mask"]), type=torch.equal(x["qwen_type"], y["qwen_type"]),
                 folders=all(torch.equal(x["folders"][k], y["folders"][k]) for k in x["folders"]))
        if not all(d.values()):
            bad.append((i, d))
    check(name, len(ra) == len(rb) and not bad, dict(rows=len(ra), bad=bad[:3],
                                                       gen_sha=[r["teacher_info"]["gen_sha"] for r in ra][:4]))


model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
T = NEW.BatchedTeacherB2D(model, a.fold, device="cuda", cache_root=a.cache_root)
check("new_init_has_lock", hasattr(T, "tok_lock") and T.PAD == T.tok.pad_token_id, dict(PAD=T.PAD))
E = TB._mods()
S = sys.modules["sft_common"]
idx = E.read_all_index(__import__("pathlib").Path(a.cache_root))
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
val = [r for p, r in items if p.startswith("val") and r["token"] in idx and idx[r["token"]]["teacher"] == a.fold]
by_clip = collections.OrderedDict()
for r in sorted(val, key=lambda x: x["token"]):
    by_clip.setdefault(r["scene_token"], []).append(r)
clips = list(by_clip)
rng = np.random.RandomState(20261126)
sel = [by_clip[clips[ci]][rng.randint(len(by_clip[clips[ci]]))] for ci in rng.permutation(len(clips))[:16]]
inputs = [(S.load_images(r, True, "prev_first", 6), S.build_user_text(r)) for r in sel]
RES["samples"] = [r["token"] for r in sel]
RES["warmup"] = T.warmup()

for name, rows in (("full16", inputs), ("part5", inputs[:5])):
    t0 = time.time()
    rn, bn = NEW.BatchedTeacherB2D.infer_batch(T, rows, pad_mode="replica", return_folders=True)
    t1 = time.time()
    ro, bo = OLD.BatchedTeacherB2D.infer_batch(T, rows, pad_mode="replica", return_folders=True)
    t2 = time.time()
    RES[name] = dict(new_s=round(t1 - t0, 1), old_s=round(t2 - t1, 1), binfo_new=bn, binfo_old=bo)
    same_rows(f"{name}_new_vs_old", rn, ro)
    check(f"{name}_layout_ok", all(r["teacher_info"]["layout_ok"] for r in rn))

# ---- 소켓 종단: 수정판 서버 ↔ 옛 경로
from multiprocessing.connection import Client  # noqa: E402
d = tempfile.mkdtemp(prefix="laqts_id_")
sock, key = os.path.join(d, "t.sock"), b"identity-test"
# serve() 는 signal.signal 을 부르는데 주 스레드에서만 된다 — 시험은 serve 를 다른 스레드에서 돌리므로 신호 등록만 막는다(서버 코드는 그대로)
NEW.signal.signal = lambda *x, **k: None
srv = NEW.TeacherServer(T, sock, key, max_wait=0.5, active_window=60.0)
threading.Thread(target=srv.serve, daemon=True).start()
while not os.path.exists(sock):
    time.sleep(0.1)
conn = Client(sock, family="AF_UNIX", authkey=key)
conn.send(dict(op="hello"))
hello = conn.recv()
check("socket_hello", hello.get("ok") and hello["info"].get("server_file") == os.path.basename(NEW.__file__), hello["info"].get("server_file"))
reqs = []
for j, r in enumerate(sel[:3]):
    ims = S.load_images(r, True, "prev_first", 6)
    reqs.append(dict(op="infer", command=[4, 1, 2][j], target_point=[1.5 * j, 20.0 + j], ego=[3.0 + j, 0.1 * j, -0.02 * j],
                     imgs=[np.asarray(im, dtype=np.uint8) for im in ims], sim_t=0.5 * j, prev_available=True, route="identity"))
for j, q in enumerate(reqs):
    conn.send(q)
    rep = conn.recv()
    imgs, text, line, key_, cmd, tp = OLD.BatchedTeacherB2D.prepare(T, q)
    ro, _ = OLD.BatchedTeacherB2D.infer_batch(T, [(imgs, text)], pad_mode="replica")
    old_bits = ro[0]["qwen_hidden"][0].to("cpu").contiguous().view(torch.int16).numpy()
    ok = (rep.get("ok") and np.array_equal(rep["qwen_hidden_bf16_as_i16"], old_bits)
          and rep["teacher_info"]["gen_ids"] == ro[0]["teacher_info"]["gen_ids"]
          and np.array_equal(rep["qwen_mask"], ro[0]["qwen_mask"][0].cpu().numpy())
          and np.array_equal(rep["qwen_type"], ro[0]["qwen_type"][0].cpu().numpy()) and rep["ego_line"] == line)
    check(f"socket_req{j}_new_server_vs_old_path", ok, dict(gen_sha=rep.get("teacher_info", {}).get("gen_sha"), err=rep.get("error")))
conn.close()
srv.stopping = True
RES["all_ok"] = all(c["ok"] for c in RES["checks"])
print(f"[결과] all_ok={RES['all_ok']} ({sum(c['ok'] for c in RES['checks'])}/{len(RES['checks'])})", flush=True)
with open(a.out, "w") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
os._exit(0 if RES["all_ok"] else 1)
