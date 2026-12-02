# 신규(2026-12-01): T2 섞기 대조(G-shuf)의 공여 표 — navtrain 정보 pkl 의 모든 프레임 token → 다른 로그의 token.
#   로그 단위 Sattolo 순열(시드 0, 고정점 없음) → 공여 로그 안 같은 상대 위치(i mod 길이) 프레임. 길이·유형 구조는 같고 내용만 다른 장면.
#   검사(하나라도 어기면 ok=False 로 남기고 종료 코드 1): 모든 token·공여 token 이 교사 색인에 있고 layout_ok, 공여 로그 ≠ 자기 로그, 고정점 0.
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import read_teacher_index  # noqa: E402


def main(out, seed=0):
    d = pickle.load(open("data/infos/navsim_20261019/navsim_navtrain.pkl", "rb"))
    inf = d["infos"]
    toks = [i["token"] for i in inf]; logs = [i["log_name"] for i in inf]
    by = {}
    for t, lg in zip(toks, logs):
        by.setdefault(lg, []).append(t)
    u = sorted(by)
    rng = np.random.default_rng(seed)
    perm = list(range(len(u)))
    for i in range(len(u) - 1, 0, -1):               # Sattolo: 하나의 순환 → 고정점 없음
        j = int(rng.integers(0, i)); perm[i], perm[j] = perm[j], perm[i]
    tgt = {u[k]: u[perm[k]] for k in range(len(u))}
    donor = {}
    for lg, ts in by.items():
        dt = by[tgt[lg]]
        for k, t in enumerate(ts):
            donor[t] = dt[k % len(dt)]
    idx = read_teacher_index("data/navsim/laq_cache")
    log_of = dict(zip(toks, logs))
    bad_idx = [t for t in set(toks) if t not in idx or idx[t][1] is not True]
    checks = dict(n_tokens=len(donor), n_logs=len(u), fixed=sum(donor[t] == t for t in donor),
                  same_log=sum(log_of[donor[t]] == log_of[t] for t in donor), missing_or_bad_index=len(bad_idx),
                  seed=seed, rule="log-level Sattolo, same relative index mod length")
    checks["ok"] = checks["fixed"] == 0 and checks["same_log"] == 0 and checks["missing_or_bad_index"] == 0
    json.dump(dict(checks=checks, donor=donor), open(out, "w"))
    print(json.dumps(checks), bad_idx[:5])
    sys.exit(0 if checks["ok"] else 1)


if __name__ == "__main__":
    main(sys.argv[1])
