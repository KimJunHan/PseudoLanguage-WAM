"""수정(2026-11-16): navsim v1.1 PDMS 스모크용 navtest 부분 분할(hydra train_test_split) 생성.

v1.1 navtest scene_filter(num_history_frames/num_future_frames/frame_interval/has_route 등)를 그대로 복사하고
tokens 만 navtest token 중 시드 고정 무작위 N 개로, log_names 는 그 token 들이 속한 로그로 줄인다
(로그 이름은 v2 지표 캐시 목록 경로 <cache>/<log>/<type>/<token>/metric_cache.pkl 에서 읽는다).
스모크 전용 — 본 채점은 원래 navtest 분할(12,146 token)을 쓴다.
"""
import argparse
import os
import random

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-root", required=True)
    ap.add_argument("--v2-cache-csv", required=True)
    ap.add_argument("--out-dir", required=True, help="hydra 검색 경로 루트(…/pdms_v1/hydra)")
    ap.add_argument("--name", default="navtest_smoke50")
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    split_dir = os.path.join(a.v1_root, "navsim/planning/script/config/common/train_test_split")
    filt = yaml.safe_load(open(os.path.join(split_dir, "scene_filter/navtest.yaml")))
    split = yaml.safe_load(open(os.path.join(split_dir, "navtest.yaml")))
    tok2log = {}
    for p in open(a.v2_cache_csv).read().splitlines()[1:]:
        parts = p.split("/")
        tok2log[parts[-2]] = parts[-4]
    toks = random.Random(a.seed).sample(sorted(filt["tokens"]), a.n)
    missing = [t for t in toks if t not in tok2log]
    if missing:
        raise SystemExit(f"v2 캐시 목록에 없는 token {missing}")
    filt["tokens"] = toks
    filt["log_names"] = sorted({tok2log[t] for t in toks})
    assert set(filt["log_names"]) <= set(yaml.safe_load(open(os.path.join(split_dir, "scene_filter/navtest.yaml")))["log_names"])
    os.makedirs(os.path.join(a.out_dir, "train_test_split/scene_filter"), exist_ok=True)
    hdr = f"# 수정(2026-11-16): make_smoke_split.py 생성(v1.1 navtest 에서 seed={a.seed} 무작위 {a.n} token) — 스모크 전용\n"
    with open(os.path.join(a.out_dir, f"train_test_split/scene_filter/{a.name}.yaml"), "w") as f:
        f.write(hdr + yaml.safe_dump(filt, sort_keys=False))
    with open(os.path.join(a.out_dir, f"train_test_split/{a.name}.yaml"), "w") as f:
        f.write(hdr + f"defaults:\n  - scene_filter: {a.name}\n\ndata_split: {split['data_split']}\n")
    print(f"{a.name}: tokens {len(toks)}, logs {len(filt['log_names'])}")


if __name__ == "__main__":
    main()
