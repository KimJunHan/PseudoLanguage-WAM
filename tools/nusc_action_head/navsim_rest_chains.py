# 신규(2026-12-02): 행동 머리 NAVSIM — navtrain 전수 기록용 '남은 창' 목록. 기존 사슬 덤프(chains_ext 45,210 창, agentdump)에 없는
#   navtrain 후보 창(덤프 도구 select_windows 와 같은 규칙: all_windows ∩ metric cache, token 해시 정렬 = rank) 전부를 chains 형식 npz 로.
import os, os.path as osp, sys
import numpy as np
ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
sys.path.insert(0, osp.join(ROOT, "tools/navsim/headroom")); sys.path.insert(0, osp.join(ROOT, "tools/navsim/epdms92"))
import dump_eval_features_agent as DF  # noqa: E402
from mmcv import Config  # noqa: E402
DM, PN = DF.DM, DF.PN
cfg = Config.fromfile(osp.join(ROOT, "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"))
infos, meta = PN.load_pkl(cfg.data.train.ann_file)
assert meta.get("kind") == "train_hist"
wins = DM.all_windows(infos)
cache = DM.metric_cache_tokens("/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain")
wins = [w for w in wins if infos[w[-1]]["navsim_token"] in cache]
wins.sort(key=lambda w: DM.token_hash(infos[w[-1]]["navsim_token"]))
toks = np.array([infos[w[-1]]["navsim_token"] for w in wins])
ch = np.load(osp.join(ROOT, "results/navsim_epdms90_20261123/chains_ext.npz"))
have = set(ch["tokens"].astype(str))
for t, r in zip(ch["tokens"], ch["rank"]):
    assert toks[r] == t, "rank 불일치 — 후보 집합이 바뀌었다"
rest = np.array([r for r, t in enumerate(toks) if t not in have])
out = osp.join(ROOT, "results/navsim_action_head_20261202/navtrain_dump/chains_rest.npz")
np.savez(out, tokens=toks[rest], rank=rest, split=np.array(["rest"] * len(rest)))
print(f"후보 {len(toks)}, 기존 {len(have)}, 남은 {len(rest)} → {out}")
