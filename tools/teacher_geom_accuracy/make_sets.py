# 수정(2026-12-01): 사용자 지시 "교사 기하 정확도 개선 — 사전 등록 평가 집합" — 새 파일(CPU).
"""평가 E·선택 S·파일럿 학습 목록을 고정 규칙으로 만든다(results/teacher_geom_accuracy_20261201/sets.json).
규칙(docs/teacher_geom_accuracy_20261201.md §3, 결과 보기 전 고정):
  - train.B 장면(350; 현 교사 A·파일럿 교사 모두 미학습)을 sha1(SALT+scene) 오름차순 → 앞 70 % = E 장면 풀, 나머지 = S 장면 풀.
  - E = E 풀 표본을 sha1(SALT+token) 오름차순 앞 2,000. S = S 풀 표본 sha1 앞 500. (val 미사용)
  - 파일럿 학습 = train.A − holdout.A 장면 표본, 장면 안 시간순 --train_stride 간격(시작 = sha1(장면) mod stride).
  - 이전 키프레임 결손(장면 시작부) 수를 1/2/4 프레임 기준으로 보고(skip 하지 않음 — 처리 규칙은 mf_format).
infos pkl 은 이 저장소가 만든 로컬 산출물(외부 입력 아님)."""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tga_common as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_stride", type=int, default=4)
    a = ap.parse_args()
    fd = json.load(open(G.FOLD))
    A = set(fd["train"]["A"]["scenes"]); B = set(fd["train"]["B"]["scenes"]); hA = set(fd["holdout"]["A"]["scenes"])
    infos = G.load_infos()
    chain = G.prev_chain(infos)
    conds = G.scene_conditions()
    bsc = sorted(B, key=G.sha1)
    nE = int(round(len(bsc) * G.E_SCENE_FRAC))
    e_pool, s_pool = set(bsc[:nE]), set(bsc[nE:])
    E = sorted([i["token"] for i in infos if i["scene_token"] in e_pool], key=G.sha1)[:G.N_E]
    S = sorted([i["token"] for i in infos if i["scene_token"] in s_pool], key=G.sha1)[:G.N_S]
    by = {}
    for i in infos:
        by.setdefault(i["scene_token"], []).append(i)
    tr = []
    for s in sorted(A - hA):
        lst = sorted(by[s], key=lambda x: x["timestamp"])
        off = int(G.sha1(s), 16) % a.train_stride   # 장면마다 시작 위치를 sha1 로 — 장면 시작부 비율이 전체 train 과 같게
        tr += [i["token"] for i in lst[off::a.train_stride]]
    tok2 = {i["token"]: i for i in infos}
    sc = lambda toks: {tok2[t]["scene_token"] for t in toks}  # noqa: E731
    if sc(E) & sc(S) or sc(tr) & (sc(E) | sc(S)) or sc(tr) - (A - hA) or (sc(E) | sc(S)) - B:
        raise RuntimeError("장면 겹침/fold 규칙 위반")

    def missing(toks):
        c = Counter()
        for t in toks:
            ch = chain[t]
            c["miss_1prev(2F)"] += ch[1] is None
            c["miss_any_of_3prev(4F)"] += ch[3] is None
            c["miss_all_3prev"] += ch[1] is None
            c["miss_exactly2"] += (ch[1] is not None) and ch[2] is None
            c["miss_exactly1"] += (ch[2] is not None) and ch[3] is None
        c["n"] = len(toks)
        return dict(c)

    def gaps(toks):
        import numpy as np
        g = []
        for t in toks:
            ch = chain[t]
            for k in (1, 2, 3):
                if ch[k] is not None:
                    g.append((ch[0]["timestamp"] - ch[k]["timestamp"]) / 1e6 / k)
        g = np.array(g)
        return dict(per_step_s_median=float(np.median(g)), p1=float(np.percentile(g, 1)), p99=float(np.percentile(g, 99)))

    out = dict(rule="docs/teacher_geom_accuracy_20261201.md §3", salt=G.SALT, E=E, S=S, train=tr,
               n=dict(E=len(E), S=len(S), train=len(tr), E_scenes=len(sc(E)), S_scenes=len(sc(S)), train_scenes=len(sc(tr))),
               cond_E=dict(Counter(conds[tok2[t]["scene_token"]] for t in E)),
               cond_S=dict(Counter(conds[tok2[t]["scene_token"]] for t in S)),
               scene_start=dict(E=missing(E), S=missing(S), train=missing(tr), train_all=missing([i["token"] for i in infos])),
               keyframe_gap=gaps(E + tr))
    os.makedirs(G.OUT, exist_ok=True)
    json.dump(out, open(os.path.join(G.OUT, "sets.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("E", "S", "train")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
