# 수정(2026-11-27): 새 파일 — 교사 추론 가속 조사(docs/teacher_inference_speedup_20261127.md). CPU 전용, 읽기만.
#   B2D 교사 캐시 색인의 생성 토큰(gen_ids, 547)을 실제 문법(answer_grammar_b2d)으로 다시 밟아 위치마다 허용 후보 수를 센다.
#   허용 후보가 1 개인 위치(강제 토큰)는 로짓이 필요 없다 → 덩어리 순전파(jump-forward)로 한 번에 넣을 수 있다.
#   출력: 표본별 '자유 위치 수'(= 실제로 로짓·argmax 가 필요한 단계 수), 덩어리 수, 허용 후보 크기 분포.
#   사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_speedup/count_forced_b2d_20261127.py --fold A --part val --n 500 --out x.json
import argparse, json, os, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import laq_teacher_builder_b2d as TB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="A")
ap.add_argument("--part", default="val")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--out", required=True)
a = ap.parse_args()
E = TB._mods()
S = sys.modules["sft_common"]
model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
meta = S.load_meta(model)
tok = S.make_processor(model, meta["pixels"]).tokenizer
G = E.AGB.load(tok, E.AGB.MASK_FILE)
idx = E.read_all_index(__import__("pathlib").Path(os.path.join(REPO, "data", "bench2drive", "laq_cache")))
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
parts = {}
for p, r in items:
    parts[p] = parts.get(p, 0) + 1
sel = [r["token"] for p, r in items if p == a.part and r["token"] in idx and idx[r["token"]]["teacher"] == a.fold]
print("parts", parts, "selected", len(sel), flush=True)
rng = np.random.RandomState(0)
sel = [sel[i] for i in sorted(rng.choice(len(sel), min(a.n, len(sel)), replace=False))]
free_n, chunks_n, sizes = [], [], []
for t in sel:
    g = idx[t]["gen_ids"]
    st = G.start()
    free, ch, prev_free = 0, 0, True
    for i, tokid in enumerate(g):
        lst = G.allowed_list(G.key(st))
        sizes.append(len(lst))
        if len(lst) > 1:
            free += 1
        G.step(st, tokid)
    # 모델 호출 수 = 자유 위치 수 + 1(마지막 덩어리: 남은 토큰의 은닉만) — 프리필 뒤 첫 위치의 로짓은 프리필이 준다
    free_n.append(free)
res = dict(fold=a.fold, part=a.part, n=len(sel), parts=parts,
           free_mean=float(np.mean(free_n)), free_min=int(np.min(free_n)), free_max=int(np.max(free_n)),
           free_p50=float(np.median(free_n)), free_p90=float(np.percentile(free_n, 90)),
           allowed_size_hist={str(k): int(v) for k, v in zip(*np.unique(np.minimum(sizes, 3000), return_counts=True))} if len(sizes) < 0 else None,
           allowed_size_quant=dict(eq1=float(np.mean(np.array(sizes) == 1)), le10=float(np.mean(np.array(sizes) <= 10)),
                                   le100=float(np.mean(np.array(sizes) <= 100)), max=int(np.max(sizes)),
                                   mean_free=float(np.mean([s for s in sizes if s > 1]))),
           tokens=sel)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "tokens"}), flush=True)
