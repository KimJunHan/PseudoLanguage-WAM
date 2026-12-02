# 신규(2026-11-23): NAVSIM 두 프레임 확장 승차감(EC) 일관성 선택 — navtrain 연속 프레임 사슬 선택. 기존 소스 무수정.
"""navtrain 에서 '연속 프레임 사슬'(같은 로그, 0.5 s 간격으로 이어지는 평가 token 들)을 골라 token 목록을 만든다(GPU 불필요).

후보 = dump_eval_modes.all_windows(navtest 모양 4 프레임 창) ∧ navtrain 지표 캐시 = 안전 필터 덤프와 같은 103,044 창.
제외 = sha256 순위 [5000, 35000) — 시드 0·1·2 안전 헤드의 학습 창(results/navsim_safety_scorer_safe*/train_*). 헤드 표본 내 예측을 피한다.
사슬 = 남은 창의 현재 프레임을 로그별 timestamp 순으로 놓고, 바로 앞 창과 간격 ≤ 0.55 s 이면 이어 붙인 최대 구간.
  (공식 run_pdm_score_one_stage.infer_start_adjacent_mapping 과 같은 규칙: 평가 집합 안에서 시각 정렬, 직전 token 과 |Δt| ≤ 0.55 s.)
분할 = 로그 단위: sha256(log_name) 상위 64 비트 / 2^64 < 0.5 → tune, 아니면 held(보류). 같은 로그가 두 분할에 섞이지 않는다.
각 분할에서 사슬을 token_hash(첫 token) 오름차순으로 놓고 token 합이 --budget 에 이를 때까지 사슬을 통째로 담는다.
산출(--out npz): tokens, split ('tune'|'held'), log, ts_us, chain (사슬 번호), prev (직전 token, 없으면 ''), rank(sha 순위),
  + manifest(json, 같은 이름 .json).
사용: source /home1/irteam/data-vol1/hipad_env.sh; python tools/navsim/ec_consistency/select_chains.py \
    configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py --out results/navsim_ec_consistency_20261123/chains.npz
"""
import argparse
import collections
import hashlib
import json
import os
import os.path as osp
import sys
from pathlib import Path

import numpy as np

HERE = Path(osp.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent / "headroom"))
import dump_eval_modes as DM  # noqa: E402

PN = DM.PN
from mmcv import Config  # noqa: E402

GAP_S = 0.55


def log_u(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") / 2 ** 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric-cache", default="/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain")
    ap.add_argument("--exclude", type=int, nargs=2, default=[5000, 35000], help="제외할 sha 순위 구간 [a, b)")
    ap.add_argument("--budget", type=int, default=7000, help="분할마다 token 수 상한(사슬 통째로 담으므로 약간 넘을 수 있음)")
    a = ap.parse_args()
    cfg = Config.fromfile(a.config)
    src = cfg.data.train.ann_file
    infos, meta = PN.load_pkl(src)
    if meta.get("kind") != "train_hist" or "navtrain" not in osp.basename(src):
        raise ValueError(f"navtrain(train_hist) 만: {src}")
    wins = DM.all_windows(infos)
    cache = DM.metric_cache_tokens(a.metric_cache)
    wins = [w for w in wins if infos[w[-1]]["navsim_token"] in cache]
    wins.sort(key=lambda w: DM.token_hash(infos[w[-1]]["navsim_token"]))
    n_all = len(wins)
    per_log = collections.defaultdict(list)
    for r, w in enumerate(wins):
        if a.exclude[0] <= r < a.exclude[1]:
            continue
        x = infos[w[-1]]
        per_log[x["log_name"]].append((int(x["timestamp"]), x["navsim_token"], r, w[-1]))
    chains = []   # (log, [(ts, tok, rank, idx), ...])
    for lg, v in per_log.items():
        v.sort()
        if len({t for t, *_ in v}) != len(v):
            raise RuntimeError(f"{lg}: 같은 timestamp 의 창이 둘 이상")
        cur = [v[0]]
        for p, q in zip(v, v[1:]):
            if (q[0] - p[0]) / 1e6 <= GAP_S:
                cur.append(q)
            else:
                chains.append((lg, cur)); cur = [q]
        chains.append((lg, cur))
    stats = {}
    rows = []
    for sp in ("tune", "held"):
        cs = [c for c in chains if (log_u(c[0]) < 0.5) == (sp == "tune")]
        cs.sort(key=lambda c: DM.token_hash(c[1][0][1]))
        n = 0
        take = []
        for c in cs:
            if n >= a.budget:
                break
            take.append(c); n += len(c[1])
        L = np.array([len(c[1]) for c in take])
        stats[sp] = dict(tokens=int(n), chains=len(take), with_prev=int(n - len(take)), logs=len({c[0] for c in take}),
                         chain_len_mean=float(L.mean()), chain_len_p10_50_90=np.percentile(L, [10, 50, 90]).tolist(), chain_len_max=int(L.max()),
                         available_chains=len(cs), available_tokens=int(sum(len(c[1]) for c in cs)))
        for c in take:
            cid = len({r[4] for r in rows})
            prev = ""
            for k, (ts, tok, r, idx) in enumerate(c[1]):
                rows.append((tok, sp, c[0], ts, cid, prev, r))
                prev = tok
    toks = [r[0] for r in rows]
    if len(set(toks)) != len(toks):
        raise RuntimeError("token 중복")
    ev, srcs = PN.eval_frame_tokens(cfg)
    tok2win = {infos[w[-1]]["navsim_token"]: w for w in wins}
    leak = {infos[i]["token"] for t in toks for i in tok2win[t]} & ev
    if leak:
        raise RuntimeError(f"평가 분할(navtest/navhard) 프레임 token {len(leak)} 개 — 사용 금지")
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    np.savez(a.out, tokens=np.array(toks, "U64"), split=np.array([r[1] for r in rows], "U8"), log=np.array([r[2] for r in rows], "U64"),
             ts_us=np.array([r[3] for r in rows], np.int64), chain=np.array([r[4] for r in rows], np.int64),
             prev=np.array([r[5] for r in rows], "U64"), rank=np.array([r[6] for r in rows], np.int64))
    man = dict(src=src, metric_cache=a.metric_cache, n_candidates=n_all, exclude_rank=a.exclude, budget=a.budget, gap_s=GAP_S,
               leak_checked_against=srcs, stats=stats, n=len(toks),
               rule="후보 창(navtest 모양 ∧ navtrain 캐시) − sha 순위 [5000,35000) → 로그별 시각 정렬·Δt≤0.55 s 사슬 → 로그 해시로 tune/held → 사슬 해시 순 예산",
               tool="tools/navsim/ec_consistency/select_chains.py")
    Path(osp.splitext(a.out)[0] + ".json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps(man, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
