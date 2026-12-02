# 수정(2026-11-18, 검토): 새 파일 — 검토 요청 7: 서버 배치 경로(BatchedTeacherB2D.infer_batch, 서로 다른 16 행 한 배치)와
#   지금 에이전트 안 복제 배치 경로(OnlineTeacherB2D.infer: 같은 표본 16 복제·순전파 4 묶음·행 0)를 행마다 직접 비트 비교한다.
#   앞선 동일성 시험(test_teacher_server_identity_b2d_20261118.py)과 겹치지 않는 표본 16 개(다른 시드, 앞 표본 제외)를 쓴다.
#   서버와 같은 순서로 먼저 warmup()(소켓 열기 전 예열)을 돌려, 예열이 이후 결과를 바꾸지 않음도 함께 확인한다.
#   비교: qwen_hidden(bf16 전체)·qwen_mask·qwen_type·생성 토큰 547·7 폴더 은닉 → torch.equal. 캐시와의 일치는 정보.
#   (자차 줄 ego_line 은 infer() 반환에 없다 — 서버·빌더 모두 같은 TB.user_text 로 만들며 소켓 종단 시험에서 따로 대조했다)
#   사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/verify_b2d/test_teacher_server_vs_replica_b2d_20261118.py --fold A --out x.json
import argparse
import collections
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import laq_teacher_builder_b2d as TB  # noqa: E402
import laq_teacher_server_b2d_20261118 as SV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True, choices=["A", "B"])
ap.add_argument("--cache_root", default=os.path.join(REPO, "data", "bench2drive", "laq_cache"))
ap.add_argument("--prev_json", default=None, help="앞선 동일성 시험 결과(겹치는 표본 제외)")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(4)

model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
T = SV.BatchedTeacherB2D(model, a.fold, device="cuda", cache_root=a.cache_root)
E = TB._mods()
S = sys.modules["sft_common"]
idx = E.read_all_index(__import__("pathlib").Path(a.cache_root))
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
prev = set()
if a.prev_json and os.path.exists(a.prev_json):
    prev = {s["token"] for s in json.load(open(a.prev_json))["samples"]}
val = [r for p, r in items if p.startswith("val") and r["token"] in idx and idx[r["token"]]["teacher"] == a.fold and r["token"] not in prev]
by_clip = collections.OrderedDict()
for r in sorted(val, key=lambda x: x["token"]):
    by_clip.setdefault(r["scene_token"], []).append(r)
clips = list(by_clip)
rng = np.random.RandomState(20261119)
sel = [by_clip[clips[ci]][rng.randint(len(by_clip[clips[ci]]))] for ci in rng.permutation(len(clips))[:a.n]]
inputs = [(S.load_images(r, True, "prev_first", 6), S.build_user_text(r)) for r in sel]
RES = dict(fold=a.fold, excluded_prev=len(prev), samples=[r["token"] for r in sel])
RES["warmup"] = T.warmup()
print(f"[warmup] {RES['warmup']}", flush=True)

t0 = time.time()
srv, binfo = T.infer_batch(inputs, pad_mode="replica", return_folders=True)
torch.cuda.synchronize()
RES["server_batch_sec"] = round(time.time() - t0, 1)
RES["binfo"] = binfo
rows = []
for i, (im, text) in enumerate(inputs):
    s = time.time()
    o = T.infer(im, text, return_folders=True)
    r = srv[i]
    d = dict(token=sel[i]["token"], sec=round(time.time() - s, 1),
             gen_ids=o["teacher_info"]["gen_ids"] == r["teacher_info"]["gen_ids"],
             qwen_hidden=torch.equal(o["qwen_hidden"], r["qwen_hidden"]),
             qwen_mask=torch.equal(o["qwen_mask"], r["qwen_mask"]), qwen_type=torch.equal(o["qwen_type"], r["qwen_type"]),
             folders=all(torch.equal(o["folders"][k], r["folders"][k]) for k in TB.TEACHER_CACHE_FOLDERS),
             replica_gen_diff=o["teacher_info"]["replica_gen_diff"],
             cache_tok_equal=r["teacher_info"]["gen_ids"] == idx[sel[i]["token"]]["gen_ids"])
    d["bit_equal"] = all(d[k] for k in ("gen_ids", "qwen_hidden", "qwen_mask", "qwen_type", "folders"))
    if not d["bit_equal"]:
        d["maxabs_hidden"] = float((o["qwen_hidden"].float() - r["qwen_hidden"].float()).abs().max())
    rows.append(d)
    print(f"  [{'PASS' if d['bit_equal'] else 'FAIL'}] {i} {d}", flush=True)
RES["rows"] = rows
RES["n_bit_equal"] = sum(d["bit_equal"] for d in rows)
RES["n_cache_tok_equal"] = sum(d["cache_tok_equal"] for d in rows)
RES["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
json.dump(RES, open(a.out, "w"), indent=1)
print(f"[summary] fold {a.fold}: 서버 == 복제 경로 {RES['n_bit_equal']}/{len(rows)}, 캐시 토큰 일치 {RES['n_cache_tok_equal']}/{len(rows)}, "
      f"peak {RES['peak_reserved_gib']} GiB", flush=True)
sys.exit(0 if RES["n_bit_equal"] == len(rows) else 1)
