# 수정(2026-11-18): 새 파일 — 교사 서버 배치 계산(laq_teacher_server_b2d_20261118.BatchedTeacherB2D.infer_batch)이
#   행마다 (1) 교사 캐시(data/bench2drive/laq_cache, 캐시 생성기 배치 16 + 순전파 4 묶음)와 (2) 지금 폐쇄루프의 복제 배치 경로
#   (OnlineTeacherB2D.infer: 같은 표본 16 복제, 행 0)와 비트 단위로 같은지 GPU 에서 확인한다(소켓 없이 같은 프로세스).
#   표본 = 이 교사가 학습하지 않은 공식 val clip(교사 A → val.B, 교사 B → val.A; 캐시도 이 교사가 만든 것). 서로 다른 clip 에서 고른다.
#   시험:
#     full16      서로 다른 16 행 한 배치 → 행별 생성 토큰 547 개·7 폴더 은닉(bf16) == 캐시 파일(torch.equal)
#     perm16      같은 16 행을 거꾸로 → 같은 결과(행 위치 무관)
#     part5_rep   5 행 + 행 0 복제 11 행(서버 기본) → 캐시와 같음
#     part5_none  5 행 그대로(배치 5) → 캐시와 다를 수 있음(정보: 토큰 불일치·첫 불일치 위치·은닉 최대 절대차)
#     replica     OnlineTeacherB2D.infer(복제 16, 지금 에이전트 경로) 2 표본 → 캐시·full16 과 같음
#     len_mix     프롬프트 길이가 다른 행을 한 배치에 넣으면 즉시 예외(패딩 금지)
#     len_stats   (--len_stats) 교사 정답 전 표본 user 텍스트 토큰 수·val 영상 크기 분포(프롬프트 길이 고정 확인, CPU)
#   사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/verify_b2d/test_teacher_server_identity_b2d_20261118.py --fold A --out x.json
import argparse
import collections
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEAM = os.path.join(REPO, "bench2drive", "leaderboard", "team_code")
sys.path.insert(0, TEAM)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import laq_teacher_builder_b2d as TB  # noqa: E402
import laq_teacher_server_b2d_20261118 as SV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True, choices=["A", "B"])
ap.add_argument("--cache_root", default=os.path.join(REPO, "data", "bench2drive", "laq_cache"))
ap.add_argument("--out", required=True)
ap.add_argument("--len_stats", action="store_true")
ap.add_argument("--n_replica", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(4)
RES = dict(fold=a.fold, tests={})
FAILS = []


def check(name, ok, detail=None):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {json.dumps(detail, ensure_ascii=False)[:600]}" if detail else ""),
          flush=True)
    RES["tests"].setdefault(name, {}).update(dict(pass_=bool(ok), detail=detail))
    if not ok:
        FAILS.append(name)


model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
t0 = time.time()
T = SV.BatchedTeacherB2D(model, a.fold, device="cuda", cache_root=a.cache_root)
RES["load_s"] = round(time.time() - t0, 1)
E = TB._mods()
S = sys.modules["sft_common"]
idx = E.read_all_index(__import__("pathlib").Path(a.cache_root))
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
val = [(p, r) for p, r in items if p.startswith("val") and r["token"] in idx and idx[r["token"]]["teacher"] == a.fold]
by_clip = collections.OrderedDict()
for p, r in sorted(val, key=lambda x: x[1]["token"]):
    by_clip.setdefault(r["scene_token"], []).append(r)
clips = list(by_clip)
print(f"[sel] 교사 {a.fold}: val 표본 {len(val)} (part {sorted({p for p, _ in val})}), clip {len(clips)}", flush=True)
rng = np.random.RandomState(20261118)
order = rng.permutation(len(clips))
sel = []
for ci in order[:21]:   # clip 21 개에서 1 표본씩(서로 다른 장면), clip 안 위치도 무작위
    rs = by_clip[clips[ci]]
    sel.append(rs[rng.randint(len(rs))])
RES["samples"] = [dict(token=r["token"], prev_available=bool(r.get("prev_available")), command=r["command"]["raw"]) for r in sel]


def row_input(r):
    return S.load_images(r, True, "prev_first", 6), S.build_user_text(r)


def cache_folders(tok):
    return {k: torch.load(os.path.join(a.cache_root, k, f"{tok}.pt"), map_location="cpu", weights_only=True)["hidden"] for k in TB.TEACHER_CACHE_FOLDERS}


def compare(out, r):
    c = cache_folders(r["token"])
    g, cg = out["teacher_info"]["gen_ids"], idx[r["token"]]["gen_ids"]
    first = next((i for i, (x, y) in enumerate(zip(g, cg)) if x != y), None)
    d = dict(token=r["token"], tok_same=sum(int(x == y) for x, y in zip(g, cg)), first_diff=first, maxabs={})
    eq = first is None
    for k in TB.TEACHER_CACHE_FOLDERS:
        h = out["folders"][k]
        e = torch.equal(h, c[k])
        eq &= e
        d["maxabs"][k] = 0.0 if e else round(float((h.float() - c[k].float()).abs().max()), 5)
    d["bit_equal"] = bool(eq)
    return d


inputs = [row_input(r) for r in sel]


def run_batch(name, ids, pad_mode, expect_equal=True):
    rows = [inputs[i] for i in ids]
    s = time.time()
    res, binfo = T.infer_batch(rows, pad_mode=pad_mode, return_folders=True)
    torch.cuda.synchronize()
    dt = time.time() - s
    ds = [compare(o, sel[i]) for o, i in zip(res, ids)]
    n_eq = sum(d["bit_equal"] for d in ds)
    summ = dict(n=len(ds), bit_equal=n_eq, sec=round(dt, 1), binfo=binfo,
                tok_mismatch_rows=sum(d["first_diff"] is not None for d in ds),
                max_abs=max(max(d["maxabs"].values()) for d in ds), rows=ds)
    if expect_equal:
        check(f"{name}: {n_eq}/{len(ds)} 행 캐시와 비트 동일(토큰 547 + 7 폴더 bf16)", n_eq == len(ds) and binfo["pad_diff"] == 0,
              {k: v for k, v in summ.items() if k != "rows"})
    else:
        print(f"  [INFO] {name}: {n_eq}/{len(ds)} 비트 동일, 토큰 불일치 행 {summ['tok_mismatch_rows']}, 최대 절대차 {summ['max_abs']}",
              flush=True)
    RES["tests"].setdefault(name, {}).update(summ)
    return res


torch.cuda.reset_peak_memory_stats()
r16 = run_batch("full16", list(range(16)), "replica")
r16p = run_batch("perm16", list(range(15, -1, -1)), "replica")
run_batch("part5_rep", list(range(16, 21)), "replica")
run_batch("part5_none", list(range(16, 21)), "none", expect_equal=False)
RES["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
RES["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)

# 지금 에이전트 경로(복제 16 행, 행 0)
for i in [0, 16][:a.n_replica]:
    im, text = inputs[i]
    s = time.time()
    o = T.infer(im, text, return_folders=True)
    dt = time.time() - s
    d = compare(o, sel[i])
    same_as_batch = None
    if i < 16:
        same_as_batch = all(torch.equal(o["folders"][k], r16[i]["folders"][k]) for k in TB.TEACHER_CACHE_FOLDERS) and \
            o["teacher_info"]["gen_ids"] == r16[i]["teacher_info"]["gen_ids"] and torch.equal(o["qwen_hidden"], r16[i]["qwen_hidden"])
    check(f"replica[{i}]: 복제 배치 경로 == 캐시" + (" == full16 행(qwen_hidden 전체)" if i < 16 else ""),
          d["bit_equal"] and (same_as_batch in (None, True)) and o["teacher_info"]["replica_gen_diff"] == 0,
          dict(sec=round(dt, 1), same_as_batch=same_as_batch, **{k: d[k] for k in ("tok_same", "maxabs")}))

# 행 위치 무관(full16 ↔ perm16 직접)
same = all(torch.equal(r16[i]["qwen_hidden"], r16p[15 - i]["qwen_hidden"]) for i in range(16))
check("perm16 == full16 (qwen_hidden 전체, 행별)", same)

# 길이 다른 행 섞기 → 즉시 예외
im, text = inputs[0]
msg = None
try:
    T.infer_batch([inputs[1], (im, text + " Extra words.")], pad_mode="replica")
except RuntimeError as e:
    msg = str(e)
check("len_mix: 길이 다른 행을 한 배치에 넣으면 생성 전에 예외(왼쪽 패딩 금지)", msg is not None and "패딩" in msg, dict(error=msg))
k0 = T.prepare(dict(command=sel[0]["command"]["raw"], target_point=sel[0]["target_point"], ego=[0, 0, 0], imgs=[np.zeros((900, 1600, 3), np.uint8)] * 12))[3]
RES["prepare_key_example"] = str(k0)

if a.len_stats:
    s = time.time()
    n_user = collections.Counter()
    for _, r in items:
        n_user[len(T.tok(S.build_user_text(r), add_special_tokens=False)["input_ids"])] += 1
    from PIL import Image
    sizes = collections.Counter()
    for _, r in val:
        for p in S.cam_paths(r, True, "prev_first", 6):
            with Image.open(p) as im:
                sizes[im.size] += 1
    RES["len_stats"] = dict(n_records=len(items), user_tokens=dict(n_user), val_image_sizes={str(k): v for k, v in sizes.items()},
                            sec=round(time.time() - s, 1))
    check(f"len_stats: 교사 {a.fold} 배정 전 표본 {len(items)} user 토큰 수 한 가지·val 영상 크기 한 가지",
          len(n_user) == 1 and len(sizes) == 1, RES["len_stats"])

RES["fails"] = FAILS
json.dump(RES, open(a.out, "w"), indent=1, ensure_ascii=False)
print("ALL PASS" if not FAILS else f"FAIL {FAILS}", flush=True)
