# 수정(2026-12-03): 새 파일 — ablation 교사 2-fold 실험 1 표본 고정(docs/ablation_teacher_2fold_20261203.md §2).
"""train.A−holdout.A, train.B−holdout.B 에서 장면 50 개씩(rng 20261203), 장면마다 키프레임 20 개 등간격 → frames.json."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ablation_teacher_2fold_20261203/frames.json"


def main():
    fs = json.load(open(ROOT / "data/vla_teacher/v2/fold_split.json"))
    by_scene = {}
    for line in open(ROOT / "data/vla_teacher/v2/teacher_gt_train.jsonl"):
        r = json.loads(line)
        by_scene.setdefault(r["scene_token"], []).append((r["timestamp"], r["token"]))
    cache_teacher = {}
    for T in "AB":
        for line in open(ROOT / f"data/nuscenes/laq_cache/_index/teacher_{T}.jsonl"):
            r = json.loads(line)
            cache_teacher[r["token"]] = (T, r["part"])
    rng = np.random.default_rng(20261203)
    frames = []
    for F in "AB":
        pool = sorted(set(fs["train"][F]["scenes"]) - set(fs["holdout"][F]["scenes"]))
        pick = rng.choice(len(pool), size=50, replace=False)
        for i in sorted(pick):
            s = pool[i]
            toks = [t for _, t in sorted(by_scene[s])]
            idx = np.unique(np.round(np.linspace(0, len(toks) - 1, 20)).astype(int))
            if len(idx) != 20:
                raise RuntimeError(f"{s}: 키프레임 {len(toks)} < 20")
            for j in idx:
                t = toks[j]
                oof = "B" if F == "A" else "A"
                if cache_teacher[t] != (oof, f"train.{F}"):
                    raise RuntimeError(f"{t}: 캐시 교사 {cache_teacher[t]} != ({oof}, train.{F})")
                frames.append(dict(token=t, scene=s, fold=F, infold_teacher=F, oof_teacher=oof))
    json.dump(dict(seed=20261203, n=len(frames), frames=frames), open(OUT, "w"), indent=0)
    print(len(frames), "frames", len({f['scene'] for f in frames}), "scenes")


if __name__ == "__main__":
    main()
