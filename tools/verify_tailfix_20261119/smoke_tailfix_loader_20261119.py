# 수정(2026-11-19): 새 파일 — 평가 전용 tailfix config 의 test 파이프라인 교사 로더(LoadTeacherCacheNusc)가 새 링크 루트를 통해
#   고친 표본에서 배치 16 재생성 값을 읽고, 나머지 표본은 원본 config 로더와 비트 동일한 값을 읽는지(CPU, 모델 미적재).
#   - 두 로더를 각 config 의 data.test.pipeline 항목에서 그대로 만든다(_meta.json meta_expect 대조·색인 layout_ok 검사 포함).
#   - 대상: 그 config 의 data.test.ann_file infos 중 고친 표본 전부 + 나머지 무작위 N.
#   - 고친 표본: 새 로더 qwen_hidden 폴더 구간 == overlay 파일 hidden, 링크 해석 파일 sha == manifest sha256_new,
#     원본 로더 값과 다름(context 등 max_abs_diff 0 인 폴더는 같음). 나머지: qwen_hidden·qwen_mask·qwen_type 비트 동일.
import argparse
import glob
import hashlib
import json
import os
import pickle
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
os.chdir(REPO)
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--orig_cfg", required=True); ap.add_argument("--fix_cfg", required=True); ap.add_argument("--overlay", required=True)
ap.add_argument("--n_random", type=int, default=200); ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(4)


def loader(p):
    cfg = Config.fromfile(p, import_custom_modules=False)
    tl = [dict(x) for x in cfg.data.test.pipeline if x["type"] == "LoadTeacherCacheNusc"]
    assert len(tl) == 1
    tl = tl[0]; tl.pop("type")
    return LoadTeacherCacheNusc(**tl), tl["cache_root"], cfg.data.test.ann_file


def fsha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


Lo, ro, ann = loader(a.orig_cfg)
Lf, rf, ann_f = loader(a.fix_cfg)
assert ann == ann_f and ro != rf, (ann, ann_f, ro, rf)
fix = {}
for mp in glob.glob(os.path.join(a.overlay, "manifest_teacher_*.json")) + glob.glob(os.path.join(a.overlay, "copy_overlay_manifest.json")):
    fix.update({s["token"]: s for s in json.load(open(mp))["samples"]})
d = pickle.load(open(ann, "rb"))
infos = d["infos"] if isinstance(d, dict) else d
toks = list(dict.fromkeys(i["token"] for i in infos))
fixed_in = [t for t in toks if t in fix]
rest = random.Random(20261119).sample([t for t in toks if t not in fix], a.n_random)
res = dict(orig_cfg=a.orig_cfg, fix_cfg=a.fix_cfg, orig_root=ro, fix_root=rf, ann=ann, n_infos=len(infos), n_unique_tokens=len(toks),
           fixed_total=len(fix), fixed_in_ann=len(fixed_in), fixed_not_in_ann=sorted(set(fix) - set(toks)), samples=[], problems=[])
print(f"orig {ro} | fix {rf} | ann {ann} infos {len(infos)} | 고친 표본 {len(fixed_in)}/{len(fix)} | 무작위 {len(rest)}", flush=True)
for t in fixed_in + rest:
    oo, of = Lo(dict(token=t)), Lf(dict(token=t))
    ho, hf = oo["qwen_hidden"].data[0], of["qwen_hidden"].data[0]
    ent = dict(token=t, fixed=t in fix)
    if t in fix:
        off, ok = 0, True
        per = {}
        for k in Lf.folders:
            fp = os.path.join(REPO, rf, k, f"{t}.pt")
            h = torch.load(fp, map_location="cpu", weights_only=True)["hidden"]
            L = h.shape[0]
            sf, so = hf[off:off + L], ho[off:off + L]
            off += L
            f_ok = fsha(os.path.realpath(fp)) == fix[t]["files"][k]["sha256_new"]
            s_ok = torch.equal(sf, h)
            ch = not torch.equal(sf, so)
            ok &= f_ok and s_ok and ch == (fix[t]["files"][k]["max_abs_diff"] > 0)
            per[k] = dict(file_sha_eq_manifest_new=f_ok, loaded_eq_overlay=s_ok, differs_from_orig=ch)
        ok &= off == hf.shape[0] and torch.equal(of["qwen_mask"].data, oo["qwen_mask"].data) and torch.equal(of["qwen_type"].data, oo["qwen_type"].data)
        ent.update(ok=ok, per_folder=per)
    else:
        ok = torch.equal(hf, ho) and torch.equal(of["qwen_mask"].data, oo["qwen_mask"].data) and torch.equal(of["qwen_type"].data, oo["qwen_type"].data)
        ent.update(ok=ok)
    if not ent["ok"]:
        res["problems"].append(t)
    res["samples"].append(ent)
res["summary"] = dict(fixed_checked=len(fixed_in), fixed_ok=sum(e["ok"] for e in res["samples"] if e["fixed"]),
                      unchanged_checked=len(rest), unchanged_ok=sum(e["ok"] for e in res["samples"] if not e["fixed"]))
res["pass"] = not res["problems"] and len(fixed_in) > 0
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res["summary"]), "PASS" if res["pass"] else f"FAIL {res['problems'][:5]}", flush=True)
