# 수정(2026-12-01): 사용자 지시 "다중 표본 합의 스크립트 CPU 시험" — 새 파일. 실패 시 종료 코드 1.
"""C1 N 개 같은 답(탐욕 복제) → τ 와 무관하게 합의 = 탐욕(물체 집합·위치 동일).
C2 서로 다른 장면 답만 섞으면 τ = 0.5 에서 남는 칸이 거의 없음(지지도는 같은 영상 근거에서만 쌓임).
C3 평가기: 탐욕 답 S 채점이 tg 도구의 규칙과 같은 정의로 돈다(수치 출력, 판정 아님)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tga_common as G
from consensus_vote import vote
sets = G.load_sets(); toks = sets["S"]
greedy = G.load_current_teacher_train(toks)
fails = []
for t in toks:
    for tau in (0.25, 0.5, 0.75):
        c = vote([greedy[t]] * 8, 8, tau)
        a = sorted((o["cls"], round(o["x"], 3), round(o["y"], 3)) for o in greedy[t])
        b = sorted((o["cls"], round(o["x"], 3), round(o["y"], 3)) for o in c)
        # 같은 답 안에 같은 클래스 2 m 안 칸이 둘 있으면 한 군집에 묶이지 않고 따로 남아야 함(답마다 1 개만 붙임)
        if a != b:
            fails.append((t, tau, len(a), len(b))); break
mix = []
for i, t in enumerate(toks[:200]):
    others = [greedy[toks[(i + 50 * k) % len(toks)]] for k in range(1, 8)]
    mix.append(len(vote([greedy[t]] + others, 8, 0.5)) / max(1, len(greedy[t])))
infos = {i["token"]: i for i in G.load_infos()}
rt, rg = G.evaluate(greedy, toks, infos, G.label8(toks), G.scene_conditions())
s = G.summarize(rt, rg)["all"]
res = dict(C1_fail=len(fails), C2_kept_frac_mixed=float(np.mean(mix)),
           C3_greedy_S=dict(prec2=s["prec2"], rec8_2=s["rec8_2"], dr_abs=s["dr_abs_2m"], ave=s.get("ave")), PASS=not fails and np.mean(mix) < 0.2)
print(json.dumps(res, indent=1, default=float)); json.dump(res, open(os.path.join(G.OUT, "test_consensus_cpu.json"), "w"), indent=1, default=float)
sys.exit(0 if res["PASS"] else 1)
