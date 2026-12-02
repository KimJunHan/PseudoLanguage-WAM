# 수정(2026-11-19): 새 파일 — 새 캐시 루트(laq_cache_tailfix_20261119)의 링크 검사.
#   (1) 모든 .pt(7 폴더 × 49,929)를 새 루트 경로로 열거 → 링크 해석 결과(realpath)가 원본의 같은 파일이거나(9 표본 제외 전부)
#       overlay 파일(9 표본 × 7)인지. 원본 쪽에 같은 상대 경로 집합이 있는지.
#   (2) sha256: overlay 63 파일은 새 루트 경로로 읽은 sha == manifest sha256_new(그리고 ≠ sha256_old == 원본 파일 sha),
#       Route359 의 나머지 399 파일과 무작위 표본 N 개는 새 루트 경로로 읽은 sha == 원본 경로로 읽은 sha.
#   (3) 색인: teacher_A 는 원본 링크, teacher_B 사본은 9 줄만 overlay 색인 줄과 같고 나머지 줄은 원본과 바이트 동일.
#   (4) _meta.json 은 원본 링크이고 내용 동일.
import argparse
import hashlib
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--orig", default="/home1/irteam/data-vol1/src/HiP-AD/data/bench2drive/laq_cache")
ap.add_argument("--root", default="/home1/irteam/data-vol1/src/HiP-AD/data/bench2drive/laq_cache_tailfix_20261119")
ap.add_argument("--overlay", default="/home1/irteam/data-vol1/src/HiP-AD/results/b2d_teacher_cache_fix_20261119/foldB_tailfix")
ap.add_argument("--n_random", type=int, default=300)
ap.add_argument("--out", required=True)
a = ap.parse_args()
O, N, V = (os.path.realpath(p) for p in (a.orig, a.root, a.overlay))
FOLDERS = ["context", "detection", "tracking", "map", "motion", "plan", "action"]
man = json.load(open(os.path.join(V, "manifest.json")))
fix = {s["token"]: s for s in man["samples"]}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


res = dict(root=N, orig=O, overlay=V, folders={}, problems=[])
allrel = []
for k in FOLDERS:
    n_orig = n_fix = 0
    rel_new, rel_old = set(), set()
    for clip in os.listdir(os.path.join(N, k)):
        if clip.startswith(".") or clip == "_meta.json":
            continue
        for f in os.listdir(os.path.join(N, k, clip)):     # 링크된 클립 폴더도 따라 들어감
            if not f.endswith(".pt"):
                continue
            t = f"{clip}/{f[:-3]}"
            rel_new.add(t)
            rp = os.path.realpath(os.path.join(N, k, clip, f))
            exp = os.path.join(V, k, clip, f) if t in fix else os.path.join(O, k, clip, f)
            if rp != os.path.realpath(exp):
                res["problems"].append(f"{k}/{t}: {rp} != {exp}")
            n_fix += t in fix; n_orig += t not in fix
    for clip in os.listdir(os.path.join(O, k)):
        if clip.startswith(".") or clip == "_meta.json":
            continue
        rel_old |= {f"{clip}/{f[:-3]}" for f in os.listdir(os.path.join(O, k, clip)) if f.endswith(".pt")}
    if rel_new != rel_old:
        res["problems"].append(f"{k}: 상대 경로 집합 다름 (+{len(rel_new - rel_old)} -{len(rel_old - rel_new)})")
    mp = os.path.join(N, k, "_meta.json")
    meta_ok = os.path.islink(mp) and os.path.realpath(mp) == os.path.realpath(os.path.join(O, k, "_meta.json")) \
        and open(mp, "rb").read() == open(os.path.join(O, k, "_meta.json"), "rb").read()
    if not meta_ok:
        res["problems"].append(f"{k}: _meta.json 링크 이상")
    res["folders"][k] = dict(n_files=len(rel_new), n_link_orig=n_orig, n_link_fix=n_fix, meta_link_ok=meta_ok)
    allrel += [(k, t) for t in rel_new if t not in fix]
    print(k, res["folders"][k], flush=True)

# (2) sha
n_fix_ok = 0
for t, s in fix.items():
    for k in FOLDERS:
        hn = sha(os.path.join(N, k, f"{t}.pt"))
        ho = sha(os.path.join(O, k, f"{t}.pt"))
        # context 폴더는 프롬프트 은닉이라 배치 크기와 무관하게 비트 동일(max_abs_diff 0) → 새·원본 sha 가 같아야 정상
        ok = hn == s["files"][k]["sha256_new"] and ho == s["files"][k]["sha256_old"] and \
            ((hn != ho) == (s["files"][k]["max_abs_diff"] > 0))
        n_fix_ok += ok
        if not ok:
            res["problems"].append(f"sha fix {k}/{t}")
C = next(iter(fix)).split("/")[0]
same = [(k, t) for (k, t) in allrel if t.startswith(C + "/")]
rnd = random.Random(20261119).sample([x for x in allrel if not x[1].startswith(C + "/")], a.n_random)
n_same_ok = 0
for k, t in same + rnd:
    ok = sha(os.path.join(N, k, f"{t}.pt")) == sha(os.path.join(O, k, f"{t}.pt"))
    n_same_ok += ok
    if not ok:
        res["problems"].append(f"sha same {k}/{t}")
res["sha"] = dict(fix_ok=n_fix_ok, fix_total=63, route359_unchanged_ok=sum(1 for _ in same), random_unchanged=len(rnd),
                  unchanged_ok=n_same_ok, unchanged_total=len(same) + len(rnd))

# (3) 색인
newl = {json.loads(l)["token"]: l for l in open(os.path.join(V, "_index", "teacher_B.tailfix.jsonl"))}
idx = {}
for f in sorted(os.listdir(os.path.join(O, "_index"))):
    pn, po = os.path.join(N, "_index", f), os.path.join(O, "_index", f)
    if f.startswith("teacher_A."):
        ok = os.path.islink(pn) and os.path.realpath(pn) == os.path.realpath(po)
        idx[f] = dict(link=ok)
    else:
        ln_n, ln_o = open(pn).readlines(), open(po).readlines()
        rep = diff_other = 0
        ok = len(ln_n) == len(ln_o)
        for x, y in zip(ln_n, ln_o):
            t = json.loads(y)["token"]
            if t in newl:
                rep += 1; ok &= x == newl[t] and json.loads(x)["token"] == t
            else:
                diff_other += x != y
        ok &= diff_other == 0
        idx[f] = dict(copy=True, lines=len(ln_n), replaced=rep, other_lines_differ=diff_other, ok=ok, sha256=sha(pn))
    if not (idx[f].get("link") or idx[f].get("ok")):
        res["problems"].append(f"index {f}")
res["index"] = idx
res["pass"] = not res["problems"]
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k not in ("folders",)}, ensure_ascii=False)[:2000])
print("PASS" if res["pass"] else "FAIL")
