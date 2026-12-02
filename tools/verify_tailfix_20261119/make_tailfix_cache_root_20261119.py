# 수정(2026-11-19): 새 파일 — NAVSIM(navtest·navhard)·nuScenes 교사 캐시의 짧은 배치 표본을 배치 16 재생성 값으로 바꾼
#   "새 캐시 루트"를 심볼릭 링크로 만든다(B2D make_tailfix_cache_root_b2d_20261119.py 의 평평한 폴더 판).
#   원본 루트는 읽기만 한다. 새 루트 구성:
#     <폴더>/_meta.json          → 원본 링크
#     <폴더>/<token>.pt          → 파일 단위 링크(고친 표본은 overlay 파일, 나머지는 원본 파일). 폴더는 실제 디렉터리.
#     _index/<고친 표본이 든 색인> → 원본 사본에서 그 줄만 overlay 색인 줄로 교체(줄 순서·나머지 줄 바이트 유지)
#     _index/<나머지 파일>        → 원본 링크(navhard copy_manifest.json 포함)
#   navhard 의 복사 색인(teacher_<T>.copy.jsonl)에 든 navtest 복사 표본은 overlay(navsim_navhard)에 navtest overlay 파일의 바이트
#   사본이 있고, 그 줄은 원래 복사 생성기와 같은 형식 dict(navtest 새 색인 줄, copied_from=<navtest overlay>, copy_sha256=새 sha)로 바꾼다.
#   생성기 잠금 파일(.meta.lock 등 점으로 시작)은 링크하지 않는다. 이미 있으면 거부.
import argparse
import glob
import hashlib
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--orig", required=True)
ap.add_argument("--overlay", required=True, help="results/teacher_cache_tailfix_20261119/<dataset>")
ap.add_argument("--out", required=True)
a = ap.parse_args()
O, V, N = (os.path.realpath(p) for p in (a.orig, a.overlay, a.out))
if os.path.lexists(a.out) or os.path.exists(N):
    raise SystemExit(f"[거부] 이미 있음: {a.out}")
FOLDERS = ["context", "detection", "tracking", "motion", "map", "plan", "action"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


mans = sorted(glob.glob(os.path.join(V, "manifest_teacher_*.json")))
if not mans:
    raise SystemExit("[거부] overlay manifest 없음")
fix, man_sha = {}, {}
for mp in mans:
    m = json.load(open(mp))
    if not m.get("all_checks_pass"):
        raise SystemExit(f"[거부] {mp}: all_checks_pass 아님")
    man_sha[os.path.basename(mp)] = sha(mp)
    for s in m["samples"]:
        fix[s["token"]] = s
new_lines = {}
for ip in glob.glob(os.path.join(V, "_index", "*.tailfix.jsonl")):
    for ln in open(ip):
        e = json.loads(ln)
        new_lines[e["token"]] = ln if ln.endswith("\n") else ln + "\n"
copy_fix = {}
cm = os.path.join(V, "copy_overlay_manifest.json")
if os.path.exists(cm):
    c = json.load(open(cm))
    if not c.get("all_checks_pass"):
        raise SystemExit("[거부] copy_overlay_manifest all_checks_pass 아님")
    man_sha["copy_overlay_manifest.json"] = sha(cm)
    for s in c["samples"]:
        copy_fix[s["token"]] = s
for ip in glob.glob(os.path.join(V, "_index", "*.copy.tailfix.jsonl")):
    for ln in open(ip):
        e = json.loads(ln)
        new_lines[e["token"]] = ln if ln.endswith("\n") else ln + "\n"
all_fix = set(fix) | set(copy_fix)
if set(new_lines) != all_fix:
    raise SystemExit(f"[거부] overlay 색인 줄 {len(new_lines)} != 고친 표본 {len(all_fix)}")
for t in all_fix:
    for k in FOLDERS:
        if not os.path.isfile(os.path.join(V, k, f"{t}.pt")):
            raise SystemExit(f"[거부] overlay 파일 없음 {k}/{t}.pt")

os.makedirs(N)
links = dict(meta=0, file_orig=0, file_fix=0)
for k in FOLDERS:
    os.makedirs(os.path.join(N, k))
    os.symlink(os.path.join(O, k, "_meta.json"), os.path.join(N, k, "_meta.json")); links["meta"] += 1
    seen = set()
    with os.scandir(os.path.join(O, k)) as it:
        for de in it:
            b = de.name
            if b == "_meta.json" or b.startswith("."):
                continue
            if not (b.endswith(".pt") and de.is_file(follow_symlinks=False)):
                raise SystemExit(f"[거부] 예상 밖 항목 {k}/{b}")
            t = b[:-3]
            seen.add(t)
            if t in all_fix:
                os.symlink(os.path.join(V, k, b), os.path.join(N, k, b)); links["file_fix"] += 1
            else:
                os.symlink(os.path.join(O, k, b), os.path.join(N, k, b)); links["file_orig"] += 1
    if not all_fix <= seen:
        raise SystemExit(f"[실패] {k}: 고친 표본 중 원본에 없는 것 {sorted(all_fix - seen)[:3]}")
os.makedirs(os.path.join(N, "_index"))
rep = {}
for f in sorted(os.listdir(os.path.join(O, "_index"))):
    src = os.path.join(O, "_index", f)
    toks = set()
    if f.endswith(".jsonl"):
        with open(src) as fi:
            toks = {json.loads(ln)["token"] for ln in fi if ln.strip()}
    if toks & all_fix:
        n = 0
        with open(src) as fi, open(os.path.join(N, "_index", f), "w") as fo:
            for ln in fi:
                t = json.loads(ln)["token"] if ln.strip() else None
                if t in new_lines:
                    fo.write(new_lines[t]); n += 1
                else:
                    fo.write(ln)
        rep[f] = n
    else:
        os.symlink(src, os.path.join(N, "_index", f))
if sum(rep.values()) != len(all_fix):
    raise SystemExit(f"[실패] 색인 교체 {rep} != {len(all_fix)}")
readme = dict(orig=O, overlay=V, out=N, links=links, index_lines_replaced=rep, fixed_generated=sorted(fix), fixed_copied=sorted(copy_fix),
              overlay_manifest_sha256=man_sha,
              new_index_sha256={f: sha(os.path.join(N, "_index", f)) for f in rep},
              note="수정(2026-11-19): 짧은 배치 표본만 배치 16(행 0 복제 채움) 재생성 값으로 바꾼 링크 루트. 원본은 읽기 전용.")
json.dump(readme, open(os.path.join(N, "TAILFIX_README.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(dict(links=links, index_lines_replaced=rep)), "->", N)
