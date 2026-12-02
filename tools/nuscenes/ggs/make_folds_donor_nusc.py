# 신규(2026-12-01): GGS-N(설계 docs/ggs_planner_design_20261201.md §4.2) 자료 분할·섞기 공여 표 — CPU 전용, val 안 씀.
#   (1) nuScenes train info pkl 을 교사 교차 적합과 같은 장면 2 겹(data/vla_teacher/v2/fold_split.json 의 train.A / train.B)으로 나눠
#       <out>/infos/nuscenes_infos_ggsA_train.pkl(미세조정), nuscenes_infos_ggsB_train.pkl(평가) 로 쓴다(원 순서 유지, metadata 그대로).
#       평가 표본 = B 의 장면 stride 4(tools/select_splat_rescore.subset_indices 와 같은 규칙: 장면 k % 4 == 0 의 모든 프레임, 순서대로 —
#       시간 뱅크가 0.5 s 연속 프레임을 보도록). 그 token 목록을 <out>/eval_tokens_B_stride4.json 로 남긴다.
#   (2) 섞기 공여 표: 겹마다 따로 장면 단위 Sattolo 순열(시드 0, 고정점 없음) → 공여 장면 안 같은 상대 위치(i mod 길이) 프레임.
#       NAVSIM 표(tools/navsim/meanflow_t2/make_donor_map.py)와 같은 규칙·형식({checks, donor}). 겹 안에서만 섞으므로 학습(A)·평가(B) 공여가 섞이지 않는다.
#       검사(어기면 ok=False, 종료 코드 1): 모든 token·공여 token 이 교사 색인에 있고 layout_ok, 공여 장면 ≠ 자기 장면, 고정점 0, 공여 겹 = 자기 겹.
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/make_folds_donor_nusc.py --out results/ggs_nusc_20261201
import argparse
import json
import os
import pickle  # 프로젝트 자체 info pkl(신뢰 자료)만 읽고 쓴다
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import read_teacher_index  # noqa: E402


def subset_indices(infos, stride):   # tools/select_splat_rescore.py 와 같은 식(그 파일은 import 시 무거워 식만 옮김)
    starts = [0] + [i for i in range(1, len(infos)) if infos[i]["scene_token"] != infos[i - 1]["scene_token"]] + [len(infos)]
    idx = []
    for k in range(0, len(starts) - 1, stride):
        idx.extend(range(starts[k], starts[k + 1]))
    return idx


def sattolo_donor(infos, seed):
    by = {}
    for i in infos:
        by.setdefault(i["scene_token"], []).append(i["token"])
    u = sorted(by)
    rng = np.random.default_rng(seed)
    perm = list(range(len(u)))
    for i in range(len(u) - 1, 0, -1):
        j = int(rng.integers(0, i)); perm[i], perm[j] = perm[j], perm[i]
    tgt = {u[k]: u[perm[k]] for k in range(len(u))}
    donor = {}
    for sc, ts in by.items():
        dt = by[tgt[sc]]
        for k, t in enumerate(ts):
            donor[t] = dt[k % len(dt)]
    return donor, len(u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"))
    ap.add_argument("--folds", default=os.path.join(ROOT, "data/vla_teacher/v2/fold_split.json"))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pickle.load(open(a.pkl, "rb"))
    infos = d["infos"]
    fs = json.load(open(a.folds))
    scA, scB = set(fs["train"]["A"]["scenes"]), set(fs["train"]["B"]["scenes"])
    if scA & scB:
        raise RuntimeError("겹 A·B 장면이 겹친다")
    allsc = {i["scene_token"] for i in infos}
    if allsc != scA | scB:
        raise RuntimeError(f"train 장면 {len(allsc)} 과 겹 장면 {len(scA | scB)} 불일치")
    fold = {}
    os.makedirs(os.path.join(a.out, "infos"), exist_ok=True)
    out = {}
    for name, sc in (("A", scA), ("B", scB)):
        sub = [i for i in infos if i["scene_token"] in sc]
        p = os.path.join(a.out, "infos", f"nuscenes_infos_ggs{name}_train.pkl")
        pickle.dump(dict(infos=sub, metadata=dict(d.get("metadata", {}), ggs_fold=name, source=a.pkl)), open(p, "wb"), protocol=4)
        for i in sub:
            fold[i["token"]] = name
        out[name] = dict(pkl=p, n=len(sub), n_scenes=len(sc))
        if name == "B":
            idx = subset_indices(sub, a.stride)
            ev = [sub[k]["token"] for k in idx]
            json.dump(dict(rule=f"B 장면 stride {a.stride}(장면 k % {a.stride} == 0 의 모든 프레임, pkl 순서)", n=len(ev),
                           n_scenes=len({sub[k]['scene_token'] for k in idx}), indices=idx, tokens=ev),
                      open(os.path.join(a.out, "eval_tokens_B_stride4.json"), "w"))
            out["B_eval"] = dict(n=len(ev), n_scenes=len({sub[k]["scene_token"] for k in idx}))
    donor = {}
    nsc = 0
    for name, sc in (("A", scA), ("B", scB)):
        dn, n = sattolo_donor([i for i in infos if i["scene_token"] in sc], a.seed)
        donor.update(dn); nsc += n
    idx = read_teacher_index(os.path.join(ROOT, "data/nuscenes/laq_cache"))
    scene_of = {i["token"]: i["scene_token"] for i in infos}
    bad_idx = [t for t in scene_of if t not in idx or idx[t][1] is not True]
    checks = dict(n_tokens=len(donor), n_scenes=nsc, fixed=sum(donor[t] == t for t in donor),
                  same_scene=sum(scene_of[donor[t]] == scene_of[t] for t in donor),
                  cross_fold=sum(fold[donor[t]] != fold[t] for t in donor), missing_or_bad_index=len(bad_idx),
                  seed=a.seed, rule="fold 안 scene-level Sattolo, same relative index mod length")
    checks["ok"] = (checks["fixed"] == 0 and checks["same_scene"] == 0 and checks["cross_fold"] == 0
                    and checks["missing_or_bad_index"] == 0 and len(donor) == len(infos))
    json.dump(dict(checks=checks, donor=donor), open(os.path.join(a.out, "donor_map_nusc_train.json"), "w"))
    print(json.dumps(dict(folds=out, checks=checks), ensure_ascii=False, indent=1))
    sys.exit(0 if checks["ok"] else 1)


if __name__ == "__main__":
    main()
