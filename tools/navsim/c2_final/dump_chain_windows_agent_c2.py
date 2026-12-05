# 수정(2026-12-05): NAVSIM 통합 C2 최종(docs/c2_final_navsim_prereg_20261205.md) — tools/navsim/epdms92/dump_chain_windows_agent.py 의 사본(원본 무수정).
#   바뀐 것: DF 를 C2 사본(dump_eval_features_agent_c2)으로 바꿈. C2 디코더의 미래 점유 재채점(eval 전용, plan_decoder.rescore 앞에서 마지막 층 logit 을 바꿈)을 가로채 그 뒤 logit 을 cap['cls_occ'] 로 남기고,
#   '마지막 plan_cls_branch 출력 == 선택에 쓰인 logit' 단언을 'C2 재채점 뒤 logit == 선택에 쓰인 logit' 으로 바꾼다(C2 디코더가 아니면 원래 단언 그대로).
#   기록 키·형식·나머지 단언은 같다(feat16 = 마지막 plan_cls_branch 입력, 의미 동일).
# 신규(2026-11-30): 3 단계 — dump_chain_windows_map.py 사본, DF 만 에이전트 기록판(dump_eval_features_agent)으로. 미실행(승인 대기).
# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 선택지 (1) — tools/navsim/ec_consistency/dump_chain_windows.py 사본, DF 만 지도 기록판으로.
# 신규(2026-11-23): EC 일관성 선택 — navtrain 사슬 token 의 16 후보·특징 덤프. 기존 소스 무수정(창 선택 함수만 이 프로세스 안에서 교체).
"""tools/navsim/headroom/dump_eval_features.py 를 그대로 실행하되, 창 집합만 select_chains.py 의 token 목록(chains.npz)[--start, +--count)
로 바꾼다. 추론 경로·결정성(HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False, seed 0, batch 1, 창 경계 뱅크 초기화)·hook·단언·산출 형식
(chunk_XXXX.npz → modes.npz, manifest.json, DONE)은 원본과 같다. 각 창은 독립 추론(창마다 시간 뱅크 초기화)이라 사슬 순서와 무관하다.
누출 검사: navtest/navhard 프레임 token 과 겹치면 멈춤, 안전 헤드 학습 순위 [5000, 35000) 의 token 이 있으면 멈춤.
사용: HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/navsim/ec_consistency/dump_chain_windows.py \
    <config> <ckpt> --chains <chains.npz> --out <dir> --start 0 --count 9000
"""
import os
import os.path as osp
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(osp.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent / "headroom"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "epdms92"))   # 수정(2026-12-05)
import dump_eval_features_agent_c2 as DF  # noqa: E402  수정(2026-11-30): 예측 지도 + 에이전트 기록판

DM, PN = DF.DM, DF.PN


def _pop_arg(name):
    v = sys.argv[sys.argv.index(name) + 1]
    i = sys.argv.index(name)
    del sys.argv[i:i + 2]
    return v


def make_select(chains_path):
    z = np.load(chains_path)
    toks_all = [str(t) for t in z["tokens"]]
    rank = z["rank"]
    if ((rank >= 5000) & (rank < 35000)).any():
        raise RuntimeError("사슬 목록에 안전 헤드 학습 순위 [5000,35000) token 이 있다")

    def select_windows(cfg, start, count, metric_cache, heldout):
        if heldout is not None:
            raise RuntimeError("--heldout-tokens 는 쓰지 않는다")
        src = cfg.data.train.ann_file
        infos, meta = PN.load_pkl(src)
        if meta.get("kind") != "train_hist" or "navtrain" not in osp.basename(src):
            raise ValueError(f"navtrain(train_hist) 만: {src}")
        wins = DM.all_windows(infos)
        cache = DM.metric_cache_tokens(metric_cache)
        wins = [w for w in wins if infos[w[-1]]["navsim_token"] in cache]
        wins.sort(key=lambda w: DM.token_hash(infos[w[-1]]["navsim_token"]))
        tok2 = {infos[w[-1]]["navsim_token"]: (r, w) for r, w in enumerate(wins)}
        want = toks_all[start:start + count]
        if len(want) != count:
            raise RuntimeError(f"사슬 목록 {len(toks_all)} 에서 [{start}, {start + count}) 를 다 못 채움")
        miss = [t for t in want if t not in tok2]
        if miss:
            raise RuntimeError(f"후보 창에 없는 token {len(miss)} 개")
        for t, r in zip(toks_all, rank):
            if t in tok2 and tok2[t][0] != r:
                raise RuntimeError(f"{t}: 순위 {tok2[t][0]} ≠ 목록 {r} — 후보 집합이 바뀌었다")
        pick = [tok2[t][1] for t in want]
        ev, srcs = PN.eval_frame_tokens(cfg)
        leak = {infos[i]["token"] for w in pick for i in w} & ev
        if leak:
            raise RuntimeError(f"평가 분할(navtest/navhard) 프레임 token {len(leak)} 개 — 사용 금지")
        return infos, meta, pick, dict(src=src, chains=osp.abspath(chains_path), start=start, count=count, n_candidates=len(wins),
                                       leak_checked_against=srcs,
                                       rule="tools/navsim/ec_consistency/select_chains.py 사슬 token 목록 [start, start+count)")
    return select_windows


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    DF.select_windows = make_select(_pop_arg("--chains"))
    DF.main()
