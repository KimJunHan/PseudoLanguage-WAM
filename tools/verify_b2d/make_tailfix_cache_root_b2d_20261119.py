# 수정(2026-11-19): 새 파일 — 교사 B 샤드 끝 9 표본(배치 5·4 생성)을 배치 16 재생성 값으로 바꾼 "새 캐시 루트"를 심볼릭 링크로 만든다.
#   원본 data/bench2drive/laq_cache 는 읽기만 한다. 새 루트 구성:
#     <폴더>/_meta.json            → 원본 링크
#     <폴더>/<클립>                → 원본 클립 폴더 링크(Route359 제외)
#     <폴더>/<Route359>/<kf>.pt    → 파일 단위 링크(9 키프레임은 overlay 파일, 나머지는 원본)
#     _index/teacher_A.*.jsonl     → 원본 링크
#     _index/teacher_B.s{0,1}of2.jsonl → 원본 사본에서 9 줄만 overlay 색인 줄로 교체(줄 순서 유지)
#   이미 있으면 거부(덮어쓰지 않음).
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--orig", default="/home1/irteam/data-vol1/src/HiP-AD/data/bench2drive/laq_cache")
ap.add_argument("--overlay", default="/home1/irteam/data-vol1/src/HiP-AD/results/b2d_teacher_cache_fix_20261119/foldB_tailfix")
ap.add_argument("--out", default="/home1/irteam/data-vol1/src/HiP-AD/data/bench2drive/laq_cache_tailfix_20261119")
a = ap.parse_args()
O, V, N = (os.path.realpath(p) for p in (a.orig, a.overlay, a.out))
if os.path.exists(N):
    raise SystemExit(f"[거부] 이미 있음: {N}")
FOLDERS = ["context", "detection", "tracking", "map", "motion", "plan", "action"]
man = json.load(open(os.path.join(V, "manifest.json")))
if not man.get("all_checks_pass"):
    raise SystemExit("[거부] overlay manifest all_checks_pass 아님")
fix = {s["token"]: s for s in man["samples"]}
clips = {t.split("/")[0] for t in fix}
assert len(fix) == 9 and len(clips) == 1, (len(fix), clips)
C = clips.pop()
new_idx = {}
for ln in open(os.path.join(V, "_index", "teacher_B.tailfix.jsonl")):
    e = json.loads(ln)
    new_idx[e["token"]] = ln if ln.endswith("\n") else ln + "\n"
assert set(new_idx) == set(fix)

os.makedirs(N)
n_link = dict(clip_dir=0, file_orig=0, file_fix=0, meta=0)
for k in FOLDERS:
    os.makedirs(os.path.join(N, k, C))
    os.symlink(os.path.join(O, k, "_meta.json"), os.path.join(N, k, "_meta.json")); n_link["meta"] += 1
    for b in sorted(os.listdir(os.path.join(O, k))):
        src = os.path.join(O, k, b)
        if b == "_meta.json" or b.startswith("."):   # .meta.lock = 생성기 _meta 갱신용 잠금 파일(읽기 경로에는 불필요) → 링크 안 함
            continue
        if not os.path.isdir(src):
            raise SystemExit(f"[거부] 예상 밖 항목 {src}")
        if b != C:
            os.symlink(src, os.path.join(N, k, b)); n_link["clip_dir"] += 1
    for f in sorted(os.listdir(os.path.join(O, k, C))):
        t = f"{C}/{f[:-3]}"
        src = os.path.join(V, k, C, f) if t in fix else os.path.join(O, k, C, f)
        os.symlink(src, os.path.join(N, k, C, f))
        n_link["file_fix" if t in fix else "file_orig"] += 1
os.makedirs(os.path.join(N, "_index"))
rep = 0
for f in sorted(os.listdir(os.path.join(O, "_index"))):
    src = os.path.join(O, "_index", f)
    if f.startswith("teacher_B."):
        with open(src) as fi, open(os.path.join(N, "_index", f), "w") as fo:
            for ln in fi:
                t = json.loads(ln)["token"] if ln.strip() else None
                if t in new_idx:
                    fo.write(new_idx[t]); rep += 1
                else:
                    fo.write(ln)
    else:
        os.symlink(src, os.path.join(N, "_index", f))
if rep != 9:
    raise SystemExit(f"[실패] 색인 교체 {rep} != 9")
json.dump(dict(orig=O, overlay=V, out=N, clip=C, links=n_link, index_lines_replaced=rep,
               overlay_manifest_sha256=__import__("hashlib").sha256(open(os.path.join(V, "manifest.json"), "rb").read()).hexdigest()),
          open(os.path.join(N, "TAILFIX_README.json"), "w"), indent=1)
print(json.dumps(n_link), "index replaced", rep, "->", N)
