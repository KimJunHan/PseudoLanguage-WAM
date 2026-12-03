# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:5x, runtime_check.py 사본 판 — nusc_v2 구성 요소·지도·교사 답 묶음 포함): 온라인 실행부(runtime.SelStackRuntime) = 오프라인 core.sequential 동일성 시험(nuScenes val s0 구성 요소, 판정 뒤 진단 — 선택·조정 없음).
"""val 표본을 사슬 순서로 한 틱씩 runtime.step 에 넣고, judge 가 저장한 오프라인 선택(val_pick_s0.npz)과 token 별로 비교한다.
직전 판정이 다른 경우(runtime 은 시각 차 0.5 ± 0.05 s, 오프라인은 0.35–0.65 s)를 따로 센다."""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from tools.rebaseline_scenereset.selstack.runtime import SelStackRuntime  # noqa: E402
from tools.rebaseline_scenereset.selstack import run_nusc_v2 as RN  # noqa: E402


def main(seed=0, n_max=1500):
    D = RN.load_D(seed, "val")
    rt = SelStackRuntime(os.path.join(RN.W, f"components_s{seed}"))
    vp = np.load(os.path.join(RN.W, f"val_pick_s{seed}.npz"))
    assert np.array_equal(vp["tokens"], D["tokens"])
    keys = ("poses", "traj", "feat", "raw", "resc", "sel", "veto", "L", "cmd", "ego", "af", "mf", "lf")
    same = diff = prev_mismatch = 0
    last_scene = None
    for i in range(min(n_max, len(D["tokens"]))):
        if D["log"][i] != last_scene:
            rt.hist = []; last_scene = D["log"][i]
        row = {k: D[k][i] for k in keys}
        k, info = rt.step(row, float(D["ts"][i]))
        if info["has_prev"] != (D["prev"][i] >= 0):
            prev_mismatch += 1
            continue
        if k == vp["pick"][i]:
            same += 1
        else:
            diff += 1
    r = dict(seed=seed, n=same + diff, same=same, diff=diff, prev_rule_mismatch_skipped=prev_mismatch)
    print(json.dumps(r)); json.dump(r, open(os.path.join(RN.W, f"runtime_check_s{seed}.json"), "w"))


if __name__ == "__main__":
    main()
