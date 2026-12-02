# 수정(2026-11-19): 새 파일 — 평평한 교사 캐시(NAVSIM navtest·navhard, nuScenes)의 새 링크 루트 검사(CPU, 읽기 전용).
#   (1) 7 폴더 모두: 새 루트 .pt 이름 집합 == 원본 집합, 고친 표본은 overlay 파일로, 나머지는 원본의 같은 파일로 링크 해석.
#   (2) sha256: 고친 표본 7 파일은 새 루트 경로로 읽은 sha == manifest sha256_new, 원본 경로 sha == sha256_old.
#       나머지는 무작위 N 개를 새 루트 경로·원본 경로로 읽어 sha 동일.
#   (3) 색인: 고친 표본이 든 파일은 그 줄만 overlay 색인 줄과 바이트 동일, 나머지 줄·줄 수는 원본과 동일. 그 밖 파일은 원본 링크.
#   (4) _meta.json 은 원본 링크.
import argparse
import glob
import hashlib
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--orig", required=True); ap.add_argument("--root", required=True); ap.add_argument("--overlay", required=True)
ap.add_argument("--n_random", type=int, default=300); ap.add_argument("--out", required=True)
a = ap.parse_args()
O, N, V = (os.path.realpath(p) for p in (a.orig, a.root, a.overlay))
FOLDERS = ["context", "detection", "tracking", "motion", "map", "plan", "action"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


fix = {}
for mp in glob.glob(os.path.join(V, "manifest_teacher_*.json")):
    fix.update({s["token"]: s for s in json.load(open(mp))["samples"]})
cm = os.path.join(V, "copy_overlay_manifest.json")
if os.path.exists(cm):
    fix.update({s["token"]: s for s in json.load(open(cm))["samples"]})
new_lines = {}
for ip in glob.glob(os.path.join(V, "_index", "*.jsonl")):
    for ln in open(ip):
        new_lines[json.loads(ln)["token"]] = ln if ln.endswith("\n") else ln + "\n"
res = dict(orig=O, root=N, overlay=V, n_fixed=len(fix), folders={}, problems=[])
others = None
for k in FOLDERS:
    on = {e.name for e in os.scandir(os.path.join(O, k)) if e.name.endswith(".pt")}
    nn = {e.name for e in os.scandir(os.path.join(N, k)) if e.name.endswith(".pt")}
    if on != nn:
        res["problems"].append(f"{k}: 이름 집합 다름 (+{len(nn - on)} −{len(on - nn)})")
    n_fix = n_orig = bad = 0
    for b in nn:
        rp = os.path.realpath(os.path.join(N, k, b))
        t = b[:-3]
        want = os.path.join(V, k, b) if t in fix else os.path.realpath(os.path.join(O, k, b))
        if rp != want:
            bad += 1
            if bad <= 3:
                res["problems"].append(f"{k}/{b}: 링크 {rp} != {want}")
        n_fix += t in fix; n_orig += t not in fix
    sha_fix = []
    for t, s in fix.items():
        sn, so = sha(os.path.join(N, k, t + ".pt")), sha(os.path.join(O, k, t + ".pt"))
        okf = sn == s["files"][k]["sha256_new"] and so == s["files"][k]["sha256_old"] and \
            ((sn != so) == (s["files"][k]["max_abs_diff"] > 0))
        sha_fix.append(okf)
        if not okf:
            res["problems"].append(f"{k}/{t}: sha 불일치")
    if others is None:
        others = random.Random(20261119).sample(sorted(x[:-3] for x in on if x[:-3] not in fix), a.n_random)
    sha_rand = sum(sha(os.path.join(N, k, t + ".pt")) == sha(os.path.join(O, k, t + ".pt")) for t in others)
    if sha_rand != len(others):
        res["problems"].append(f"{k}: 무작위 sha {sha_rand}/{len(others)}")
    ml = os.path.join(N, k, "_meta.json")
    meta_ok = os.path.islink(ml) and os.path.realpath(ml) == os.path.realpath(os.path.join(O, k, "_meta.json"))
    if not meta_ok:
        res["problems"].append(f"{k}: _meta 링크 아님")
    res["folders"][k] = dict(n=len(nn), linked_overlay=n_fix, linked_orig=n_orig, bad_links=bad, fixed_sha_ok=sum(sha_fix),
                             changed_vs_orig=sum(s["files"][k]["max_abs_diff"] > 0 for s in fix.values()),
                             random_sha_equal=f"{sha_rand}/{len(others)}", meta_link=meta_ok)
    print(k, json.dumps(res["folders"][k]), flush=True)
idx = {}
for f in sorted(os.listdir(os.path.join(O, "_index"))):
    p = os.path.join(N, "_index", f)
    if os.path.islink(p):
        idx[f] = "link" if os.path.realpath(p) == os.path.realpath(os.path.join(O, "_index", f)) else "BAD_LINK"
        continue
    lo, ln_ = open(os.path.join(O, "_index", f)).readlines(), open(p).readlines()
    rep = same = bad = 0
    for x, y in zip(lo, ln_):
        t = json.loads(x)["token"]
        if t in fix:
            rep += 1; bad += y != new_lines[t]
        else:
            same += 1; bad += x != y
    idx[f] = dict(lines=len(ln_), orig_lines=len(lo), replaced=rep, unchanged=same, bad=bad)
    if bad or len(lo) != len(ln_):
        res["problems"].append(f"_index/{f}: {idx[f]}")
res["index"] = idx
res["index_replaced_total"] = sum(v["replaced"] for v in idx.values() if isinstance(v, dict))
if res["index_replaced_total"] != len(fix):
    res["problems"].append(f"색인 교체 {res['index_replaced_total']} != {len(fix)}")
res["pass"] = not res["problems"]
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(idx), "PASS" if res["pass"] else f"FAIL {res['problems'][:5]}", flush=True)
