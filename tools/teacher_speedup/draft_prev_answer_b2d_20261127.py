# 수정(2026-11-27): 새 파일 — "직전 갱신의 답을 초안으로 쓰는 추측 디코딩"(위치 고정 547 토큰이라 위치별 초안이 자연스럽다)의
#   기대 효과를 캐시만으로 추정한다(CPU, 읽기만). 캐시 키프레임은 같은 clip 안 5 프레임(=0.5 s) 간격 = 폐쇄루프 갱신 주기와 같다.
#   모의: 위치 t 부터 초안 d[t..t+k-1] 를 한 번에 검증(덩어리 순전파 1 회) → 첫 불일치 위치까지 수용 + 그 위치 토큰은 같은 호출의 로짓으로 확정.
#   강제 토큰(허용 1 개)은 초안 없이도 로짓이 필요 없으므로 기존 jump 규칙과 합쳐 '모델 호출 수'를 센다. greedy 검증이라 결과 토큰은
#   초안 없이 만든 것과 수학적으로 같다(수치는 덩어리 커널 차이만).
import argparse, json, os, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import laq_teacher_builder_b2d as TB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="A")
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--k", type=int, nargs="+", default=[4, 8, 16, 32, 64])
ap.add_argument("--out", required=True)
a = ap.parse_args()
E = TB._mods()
S = sys.modules["sft_common"]
model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
tok = S.make_processor(model, S.load_meta(model)["pixels"]).tokenizer
G = E.AGB.load(tok, E.AGB.MASK_FILE)
idx = E.read_all_index(__import__("pathlib").Path(os.path.join(REPO, "data", "bench2drive", "laq_cache")))
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
toks = {r["token"] for p, r in items if p.startswith("val") and r["token"] in idx and idx[r["token"]]["teacher"] == a.fold}
pairs = []
for t in sorted(toks):
    clip, kf = t.rsplit("/", 1)
    prev = f"{clip}/{int(kf) - 5:05d}"
    if prev in toks:
        pairs.append((prev, t))
rng = np.random.RandomState(0)
pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), min(a.n, len(pairs)), replace=False))]


def forced_mask(gen):
    st = G.start()
    f = []
    for x in gen:
        f.append(len(G.allowed_list(G.key(st))) == 1)
        G.step(st, x)
    return f


def calls_jump(f):
    # jump 만: 자유 위치마다 호출 1 회 + 마지막 덩어리 1 회
    return sum(1 for x in f if not x) + 1


def calls_draft(cur, drf, f, k):
    """위치 t 에서: 자유 위치면 초안 덩어리 검증. 덩어리 = 지금까지 쌓인 미입력 토큰 + 초안 k 개(강제 위치는 정답 토큰을 초안으로 써도 됨).
    호출 1 회로 덩어리 안 각 위치의 다음 토큰 로짓을 얻으므로, 첫 불일치(자유 위치에서 초안 ≠ 실제)까지 모두 확정 + 불일치 위치도 확정."""
    n, t, calls = len(cur), 0, 0
    while t < n:
        if f[t]:
            t += 1
            continue
        # 자유 위치 t: 앞선 미입력 토큰과 초안 d[t..t+k-1]을 함께 넣는 호출 1 회
        calls += 1
        j = t
        while j < n and j < t + k:
            if not f[j] and drf[j] != cur[j]:
                break
            j += 1
        t = j + 1 if j < n and j < t + k else j   # 불일치 위치는 이 호출의 로짓으로 확정
    return calls + 1


same, res_k = [], {k: [] for k in a.k}
jump = []
for p, c in pairs:
    gp, gc = idx[p]["gen_ids"], idx[c]["gen_ids"]
    f = forced_mask(gc)
    free = [i for i in range(len(gc)) if not f[i]]
    same.append(np.mean([gp[i] == gc[i] for i in free]))
    jump.append(calls_jump(f))
    for k in a.k:
        res_k[k].append(calls_draft(gc, gp, f, k))
out = dict(n_pairs=len(pairs), free_pos_same_as_prev=dict(mean=float(np.mean(same)), p10=float(np.percentile(same, 10)), p50=float(np.median(same))),
           calls_jump_mean=float(np.mean(jump)),
           calls_draft_mean={str(k): float(np.mean(v)) for k, v in res_k.items()},
           calls_draft_p90={str(k): float(np.percentile(v, 90)) for k, v in res_k.items()})
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out))
