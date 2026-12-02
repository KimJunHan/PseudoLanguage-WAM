# 수정(2026-12-01): 사용자 결정 "C1 — 교사 섞기(G-shuf) 대조 필수" — 새 파일. CPU 전용.
"""nuScenes train 전체(28,130 표본, 700 장면)에 대해 장면 단위 어긋남 표를 만든다.

규칙(결과를 보기 전에 고정, docs/nusc_map_gap_audit_20261201.md §7):
  - 장면을 scene_token 사전순으로 놓고 Sattolo 알고리즘(numpy RandomState(seed))으로 한 개의 순환 순열 π 를 만든다 → 고정점 0.
  - 장면 s 의 i 번째 표본(시각순) → 장면 π(s) 의 (i mod len(π(s))) 번째 표본.
  - 검사: 모든 표본의 공여 표본이 다른 장면, 공여 표본이 교사 캐시 색인에 있음(layout_ok).
  - 학습(525 장면)·판정(175 장면) 모두 같은 표를 쓴다(공여 장면은 어느 쪽에서도 올 수 있다 — 교사 내용만 다르게 하는 대조).
출력 JSON: {seed, n_samples, n_scenes, donor: {token: donor_token}, checks: {...}}
"""
import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np


def sattolo(n, rng):
    p = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.randint(0, i))       # 0 ≤ j < i (Sattolo: 자기 자신 제외)
        p[i], p[j] = p[j], p[i]
    return p


def build(infos, seed):
    by_scene = defaultdict(list)
    for x in infos:
        by_scene[x["scene_token"]].append((x["timestamp"], x["token"]))
    scenes = sorted(by_scene)
    for s in scenes:
        by_scene[s].sort()
    perm = sattolo(len(scenes), np.random.RandomState(seed))
    donor = {}
    scene_of = {}
    for si, s in enumerate(scenes):
        ds = scenes[perm[si]]
        dl = by_scene[ds]
        for i, (_, tok) in enumerate(by_scene[s]):
            donor[tok] = dl[i % len(dl)][1]
            scene_of[tok] = s
    for s in scenes:
        for _, tok in by_scene[s]:
            scene_of.setdefault(tok, s)
    return scenes, perm, donor, scene_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", default="data/infos/nuscenes_infos_train.pkl")
    ap.add_argument("--cache-root", default="data/nuscenes/laq_cache")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"이미 있다(덮어쓰지 않음): {a.out}")
    infos = pickle.load(open(a.info, "rb"))["infos"]
    scenes, perm, donor, scene_of = build(infos, a.seed)
    fixed_scene = sum(1 for i, p in enumerate(perm) if i == p)
    same_scene = sum(1 for t, d in donor.items() if scene_of[t] == scene_of[d])
    self_tok = sum(1 for t, d in donor.items() if t == d)
    # 순열이 한 개의 순환인지(Sattolo 성질)
    seen, cur, cyc = set(), 0, 0
    while cur not in seen:
        seen.add(cur); cur = perm[cur]; cyc += 1
    sys.path.insert(0, os.getcwd())
    from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import read_teacher_index
    idx = read_teacher_index(a.cache_root)
    if idx is None:
        sys.exit("교사 캐시 색인이 없다")
    missing = [d for d in set(donor.values()) if d not in idx or idx[d][1] is not True]
    checks = dict(fixed_scene=fixed_scene, same_scene=same_scene, self_token=self_tok, single_cycle=(cyc == len(scenes)),
                  donor_missing_or_bad=len(missing), n_donor_unique=len(set(donor.values())))
    checks["ok"] = bool(fixed_scene == 0 and same_scene == 0 and self_tok == 0 and cyc == len(scenes) and not missing
                        and len(donor) == len(infos))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(seed=a.seed, info=a.info, n_samples=len(donor), n_scenes=len(scenes), checks=checks, donor=donor), f)
    print(json.dumps(checks, ensure_ascii=False))
    if not checks["ok"]:
        sys.exit("검사 실패")


if __name__ == "__main__":
    main()
