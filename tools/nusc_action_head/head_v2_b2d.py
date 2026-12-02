# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — B2D 실행 진입점(head_v2.py 무수정 재사용). 사전 등록 docs/b2d_action_head_20261202.md.
"""B2D 배포 GRPO 는 학생 시드 full_s0 하나뿐이다(results/b2d_grpo_20261112/runs/ 에 full_s0 만) → '3 시드' = 같은 학생 특징(act_s0) 위
머리 초기화 시드 0/1/2 (nuScenes·NAVSIM 은 학생 시드 0/1/2 · 머리 초기화 0 고정). act_s1/s2 는 act_s0 로의 심볼릭 링크(run 스크립트가 만든다).
이 진입점은 head_v2.train_eval 의 seed 인자만 명령의 <seed> 로 바꾼다(S 군 섞기 시드 0·격자·선택 규칙·손실은 head_v2 그대로).
사용: ACTION_DS=b2d ACTION_W=results/b2d_action_head_20261202 ACTION_ALLOW_GPU=2 CUDA_VISIBLE_DEVICES=2 python tools/nusc_action_head/head_v2_b2d.py select|final <seed> <arm>
"""
import functools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get("ACTION_DS") != "b2d":
    raise SystemExit("ACTION_DS=b2d 필요")
import head_v2 as H  # noqa: E402

if len(sys.argv) < 4 or sys.argv[1] not in ("select", "final"):
    raise SystemExit("select|final <seed> <arm> 만(judge 는 judge_b2d.py)")
_seed = int(sys.argv[2])
if _seed not in (0, 1, 2):
    raise SystemExit("seed 0/1/2")
for s in (0, 1, 2):          # 학생 특징이 모든 시드에서 같은 파일인지(머리 초기화 시드만 다름)
    for sp in ("train", "val"):
        p = os.path.join(H.W, f"act_s{s}_{sp}.npz")
        if os.path.realpath(p) != os.path.realpath(os.path.join(H.W, f"act_s0_{sp}.npz")):
            raise SystemExit(f"{p} 가 act_s0_{sp}.npz 를 가리키지 않는다")
H.train_eval = functools.partial(H.train_eval, seed=_seed)
H.main()
