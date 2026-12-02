# 수정(2026-11-19): 새 파일 — navhard 캐시는 navtest 원본 프레임(input_source=navtest_gt)을 navtest 캐시에서 바이트 복사해 왔다
#   (extract_teacher_cache_navhard.copy_from). 그 가운데 navtest 짧은 배치 표본 4 개가 들어 있어, navhard overlay 에도
#   navtest overlay(배치 16 재생성) 파일을 같은 방식(바이트 사본 + sha 대조)으로 넣는다. CPU 전용, 원본은 읽기만.
#   검사: (1) navhard 입력 레코드와 navtest GT 레코드가 교사 입력 면에서 같다(system 문장·user 텍스트·영상 12 경로 → 같은 프롬프트),
#         (2) 원래 복사 색인 줄의 copy_sha256 == 원본 navtest 파일 sha(=복사 당시와 같은 원본), (3) 새 사본 sha == navtest overlay sha256_new,
#         (4) 새 복사 색인 줄 = dict(navtest overlay 색인 줄, copied_from, copy_sha256) — 원래 줄과 키 순서 동일.
import glob
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "vla_teacher"))
sys.path.insert(0, str(REPO / "tools" / "navsim"))
import extract_teacher_cache_navsim as E  # noqa: E402
import extract_teacher_cache_navhard as H  # noqa: E402
import sft_common as S  # noqa: E402

OUT = REPO / "results" / "teacher_cache_tailfix_20261119"
NT, NH = OUT / "navsim_navtest", OUT / "navsim_navhard"
NAVHARD_ROOT = Path("/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache_navhard")
NAVTEST_ROOT = Path("/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache")
FOLDERS = list(E.LN.FOLDERS)
if (NH / "copy_overlay_manifest.json").exists():
    raise SystemExit("[거부] 이미 있음")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


nt_man = {}
for mp in glob.glob(str(NT / "manifest_teacher_*.json")):
    m = json.load(open(mp))
    if not m["all_checks_pass"]:
        raise SystemExit(f"[거부] {mp} 통과 아님")
    nt_man.update({s["token"]: s for s in m["samples"]})
nt_lines = {}
for ip in glob.glob(str(NT / "_index" / "*.tailfix.jsonl")):
    for ln in open(ip):
        e = json.loads(ln); nt_lines[e["token"]] = e
copies = {}
for T in ("A", "B"):
    for ln in open(NAVHARD_ROOT / "_index" / f"teacher_{T}.copy.jsonl"):
        e = json.loads(ln)
        if e["token"] in nt_man:
            copies[e["token"]] = (T, e)
print(f"navhard 복사 표본 중 navtest 짧은 배치: {sorted(copies)}", flush=True)
inp = {}
for ln in open(H.INPUTS):
    r = json.loads(ln)
    if r["token"] in copies:
        inp[r["token"]] = r
gt = {}
for ln in open(Path(E.NS.NAVSIM_GT_DIR) / E.NS.NAVSIM_SPLIT_FILES["val"]):
    if ln.strip():
        r = json.loads(ln)
        if r["token"] in copies:
            gt[r["token"]] = r
meta = S.load_meta(str(REPO / "results/vla_teacher/navsim_merged_foldA_qa"))
ok = True
res = dict(samples=[], navtest_overlay=str(NT), navhard_root=str(NAVHARD_ROOT))
idx_new = {"A": [], "B": []}
for t, (T, e0) in sorted(copies.items()):
    a, b = E.strip_to_input(inp[t]), E.strip_to_input(gt[t])
    same_in = (S.system_text(a, meta["system"]) == S.system_text(b, meta["system"]) and S.build_user_text(a) == S.build_user_text(b)
               and S.cam_paths(a, True, "prev_first", E.LN.NUM_CAMS) == S.cam_paths(b, True, "prev_first", E.LN.NUM_CAMS)
               and inp[t].get("input_source") == "navtest_gt" and inp[t]["teacher"] == T == nt_lines[t]["teacher"])
    s = dict(token=t, teacher=T, part=e0["part"], same_teacher_input_as_navtest=same_in, files={},
             orig_batch=nt_man[t]["orig_batch"], tok_same=nt_man[t]["tok_same"], n_tokens=nt_man[t]["n_tokens"])
    for k in FOLDERS:
        src_old = NAVTEST_ROOT / k / f"{t}.pt"
        old_hard = NAVHARD_ROOT / k / f"{t}.pt"
        src_new = NT / k / f"{t}.pt"
        dst = NH / k / f"{t}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
        shutil.copyfile(src_new, tmp)
        hn = sha(tmp)
        os.replace(tmp, dst)
        f = dict(sha256_old=sha(old_hard), sha256_new=hn,
                 old_copy_sha_matches_index=(e0["copy_sha256"][k] == sha(old_hard) == sha(src_old)),
                 new_eq_navtest_overlay=(hn == nt_man[t]["files"][k]["sha256_new"]),
                 max_abs_diff=nt_man[t]["files"][k]["max_abs_diff"], mean_abs_diff=nt_man[t]["files"][k]["mean_abs_diff"])
        s["files"][k] = f
        ok &= f["old_copy_sha_matches_index"] and f["new_eq_navtest_overlay"]
    s["max_abs_diff"] = max(v["max_abs_diff"] for v in s["files"].values())
    ne = dict(nt_lines[t], copied_from=str(NT), copy_sha256={k: s["files"][k]["sha256_new"] for k in FOLDERS})
    if list(ne) != list(e0):
        raise RuntimeError(f"{t}: 복사 색인 키 순서 다름 {list(ne)} vs {list(e0)}")
    idx_new[T].append(ne)
    ok &= same_in
    res["samples"].append(s)
    print(json.dumps(dict(token=t, teacher=T, same_input=same_in, max_abs_diff=round(s["max_abs_diff"], 4))), flush=True)
(NH / "_index").mkdir(parents=True, exist_ok=True)
for T, ents in idx_new.items():
    if ents:
        with open(NH / "_index" / f"teacher_{T}.copy.tailfix.jsonl", "w") as fo:
            for e in ents:
                fo.write(json.dumps(e, ensure_ascii=False) + "\n")
res["all_checks_pass"] = bool(ok)
json.dump(res, open(NH / "copy_overlay_manifest.json", "w"), indent=1, ensure_ascii=False)
print("PASS" if ok else "FAIL", flush=True)
