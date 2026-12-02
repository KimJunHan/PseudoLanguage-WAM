# 수정(2026-11-19): 새 파일 — 평가 config(test_e3_nuim_tailfix_20261119.py)의 test 파이프라인 교사 로더가 새 캐시 루트를 통해
#   Route359 프레임 285~326 에서 배치 16 재생성 값을 읽고, 나머지 프레임은 원본 config(test_e3_nuim.py) 로더와 같은 값을 읽는지(CPU).
#   - 두 로더를 각 config 의 data.test.pipeline 항목(LoadTeacherCacheB2D)에서 그대로 만든다(_meta.json·색인을 링크 통해 읽음).
#   - 대상 프레임: Route359 의 val 프레임 전부(327) + 다른 val 프레임 무작위 N.
#   - 검사: 고친 키프레임 → 새 로더 qwen_hidden 의 폴더 구간 = overlay 파일 hidden(바이트 sha 동일), 그 파일 경로를 링크 해석한
#     파일 sha == manifest sha256_new, 원본 로더 값과는 다름(context 구간은 같음). 그 밖 → 두 로더 출력 비트 동일.
import argparse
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
import projects.mmdet3d_plugin  # noqa: E402,F401
import tools.b2d_teacher_register  # noqa: E402,F401
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading_b2d import LoadTeacherCacheB2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--orig_cfg", default="configs/b2d/v2_teacher/stage2/test_e3_nuim.py")
ap.add_argument("--fix_cfg", default="configs/b2d/v2_teacher/stage2/test_e3_nuim_tailfix_20261119.py")
ap.add_argument("--manifest", default="results/b2d_teacher_cache_fix_20261119/foldB_tailfix/manifest.json")
ap.add_argument("--n_random", type=int, default=200)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(4)


def loader(cfg_path):
    cfg = Config.fromfile(cfg_path)
    tl = [dict(x) for x in cfg.data.test.pipeline if x["type"] == "LoadTeacherCacheB2D"]
    assert len(tl) == 1
    tl = tl[0]; tl.pop("type")
    return LoadTeacherCacheB2D(**tl), tl["cache_root"], cfg.data.test.ann_file


def tsha(t):
    return hashlib.sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def fsha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


Lo, root_o, ann = loader(a.orig_cfg)
Lf, root_f, ann_f = loader(a.fix_cfg)
assert ann == ann_f, (ann, ann_f)
man = json.load(open(a.manifest))
fix = {s["token"]: s for s in man["samples"]}
C = next(iter(fix)).split("/")[0]
d = pickle.load(open(ann, "rb"))   # 프로젝트 자체 val info pkl(학습·평가가 쓰는 같은 파일)
infos = d["infos"] if isinstance(d, dict) else d
r359 = [i for i in infos if os.path.basename(i["folder"].rstrip("/")) == C]
rest = random.Random(20261119).sample([i for i in infos if os.path.basename(i["folder"].rstrip("/")) != C], a.n_random)
folders = list(Lf.folders) if hasattr(Lf, "folders") else ["context", "detection", "tracking", "motion", "map", "plan", "action"]
res = dict(orig_root=root_o, fix_root=root_f, ann=ann, folders=folders, n_route359=len(r359), n_random=len(rest), frames=[], problems=[])
print(f"orig {root_o} | fix {root_f} | Route359 프레임 {len(r359)} | 무작위 {len(rest)}", flush=True)
for is359, info in [(True, i) for i in r359] + [(False, i) for i in rest]:
    q = dict(folder=info["folder"], frame_idx=info["frame_idx"], token="x")
    oo, of = Lo(dict(q)), Lf(dict(q))
    ho, hf = oo["qwen_hidden"].data, of["qwen_hidden"].data
    ho = ho[0] if ho.dim() == 3 else ho
    hf = hf[0] if hf.dim() == 3 else hf
    key = of["teacher_key"]
    assert key == oo["teacher_key"]
    ent = dict(frame=f"{C if is359 else os.path.basename(info['folder'].rstrip('/'))}/{int(info['frame_idx'])}", key=key)
    if key in fix:
        off, ok_all = 0, True
        per = {}
        for k in folders:
            fp = os.path.join(REPO, root_f, k, f"{key}.pt")
            h = torch.load(fp, map_location="cpu", weights_only=True)["hidden"]
            L = h.shape[0]
            seg_f, seg_o = hf[off:off + L], ho[off:off + L]
            off += L
            file_ok = fsha(os.path.realpath(fp)) == fix[key]["files"][k]["sha256_new"]
            seg_ok = tsha(seg_f) == tsha(h)
            changed = not torch.equal(seg_f, seg_o)
            exp_changed = fix[key]["files"][k]["max_abs_diff"] > 0
            ok_all &= file_ok and seg_ok and (changed == exp_changed)
            per[k] = dict(file_sha_eq_manifest_new=file_ok, loaded_seg_sha_eq_file=seg_ok, differs_from_orig=changed)
        ok_all &= off == hf.shape[0]
        ent.update(fixed=True, ok=ok_all, per_folder=per, loaded_sha=tsha(hf))
    else:
        ok_all = torch.equal(hf, ho) and torch.equal(of["qwen_mask"].data, oo["qwen_mask"].data) and \
            torch.equal(of["qwen_type"].data, oo["qwen_type"].data)
        ent.update(fixed=False, ok=ok_all)
    if not ok_all:
        res["problems"].append(ent["frame"])
    res["frames"].append(ent)
fx = [e for e in res["frames"] if e["fixed"]]
res["summary"] = dict(fixed_frames=len(fx), fixed_ok=sum(e["ok"] for e in fx),
                      fixed_frame_range=[min(int(e["frame"].split("/")[-1]) for e in fx), max(int(e["frame"].split("/")[-1]) for e in fx)] if fx else None,
                      unchanged_frames=len(res["frames"]) - len(fx), unchanged_ok=sum(e["ok"] for e in res["frames"] if not e["fixed"]))
res["pass"] = not res["problems"]
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res["summary"]), "PASS" if res["pass"] else f"FAIL {res['problems'][:5]}", flush=True)
