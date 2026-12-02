# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 (c) 교사 비평가 — CPU 입력 준비. GPU 를 쓰지 않는다.
"""3 시드 모델 후보(16 × 3 = 48)를 token 별로 모아 교사 비평가(teacher_critic.py) 입력 npz 를 만든다.
출처 = results/navsim_epdms92_20261127/mapdump/{s{s}_a, s{s}_b, navtest_s{s}} 의 modes.npz(poses16, ego 좌표).
split: chain(= navtrain 사슬 창 tune+held 45,210) | navtest(12,146). navhard 는 입력 형식이 달라(2 단계 합성 프레임) 별도 — 미작성.
출력: tokens, frame_tokens, teacher('A'/'B', 교사 캐시 색인 기준), cand (n,48,8,2) ego, seed_of (48,), gen_ids (n,549).
사용: $NAVSIM_PY tools/navsim/epdms92_lang/critic_inputs.py --split chain --out results/navsim_epdms92_lang_20261130/critic/inputs_chain.npz
"""
import argparse
import glob
import json
import os

import numpy as np

MD = "results/navsim_epdms92_20261127/mapdump"
IDX = "data/navsim/laq_cache/_index"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["chain", "navtest"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per = []
    for s in (0, 1, 2):
        dirs = [f"{MD}/s{s}_a", f"{MD}/s{s}_b"] if a.split == "chain" else [f"{MD}/navtest_s{s}"]
        tk, ft, ps = [], [], []
        for dd in dirs:
            z = np.load(os.path.join(dd, "modes.npz"))
            tk.append(z["tokens"].astype(str)); ft.append(z["frame_tokens"].astype(str)); ps.append(z["poses16"][..., :2])
        tk = np.concatenate(tk); ft = np.concatenate(ft); ps = np.concatenate(ps)
        o = np.argsort(tk)
        per.append((tk[o], ft[o], ps[o]))
    for s in (1, 2):
        if not (np.array_equal(per[s][0], per[0][0]) and np.array_equal(per[s][1], per[0][1])):
            raise RuntimeError(f"시드 {s} token 목록이 시드 0 과 다르다")
    tokens, frames = per[0][0], per[0][1]
    cand = np.concatenate([p[2] for p in per], 1).astype(np.float32)          # (n,48,8,2)
    want = set(frames)
    info = {}
    for f in sorted(glob.glob(os.path.join(IDX, "teacher_*.jsonl"))):
        for line in open(f):
            i = line.find('"token": "'); t = line[i + 10:i + 26]
            if t in want:
                d = json.loads(line)
                if t in info:
                    raise RuntimeError(f"색인 중복 {t}")
                info[t] = (d["teacher"], d["gen_ids"])
    miss = want - set(info)
    if miss:
        raise RuntimeError(f"교사 답 없는 프레임 {len(miss)}")
    teacher = np.array([info[t][0] for t in frames])
    gen = np.array([info[t][1] for t in frames], np.int64)
    assert gen.shape[1] == 549
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, tokens=tokens, frame_tokens=frames, teacher=teacher, cand=cand,
                        seed_of=np.repeat(np.arange(3), 16), gen_ids=gen)
    print(json.dumps(dict(n=len(tokens), teacher=dict(zip(*[x.tolist() for x in np.unique(teacher, return_counts=True)])))), flush=True)
    print("CRITIC_INPUTS_DONE", flush=True)


if __name__ == "__main__":
    main()
