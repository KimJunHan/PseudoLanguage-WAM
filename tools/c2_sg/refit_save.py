# 신규(2026-12-03 18:2x): C2-SG 덧붙임 5 — held 판정 때 sg.py 가 모듈 가중치를 저장하지 않았다(결함).
#   같은 코드(sg.main, 해시 고정)·같은 시드·같은 train 입력으로 T 를 다시 학습하고, 끝난 모델의 state_dict 를 저장한다.
#   출력 디렉터리 = results/c2_sg_20261203/refit (자료는 링크). held 결과는 재현 기록용(판정 불변).
#   사용: python tools/c2_sg/refit_save.py --seed s
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REF = os.path.join(ROOT, "results/c2_sg_20261203/refit")
os.makedirs(REF, exist_ok=True)
for f in ("teacher_cond.npz", "data_s0.npz", "data_s1.npz", "data_s2.npz"):
    dst = os.path.join(REF, f)
    if not os.path.exists(dst):
        os.symlink(os.path.join(ROOT, "results/c2_sg_20261203", f), dst)
os.environ["C2SG_OUT"] = REF
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from tools.c2_sg import sg  # noqa: E402

_made = []


class _Rec(sg.Model):
    def __init__(s, arm):
        super().__init__(arm)
        _made.append(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    sg.Model = _Rec
    sys.argv = ["sg.py", "--arm", "T", "--seed", str(a.seed)]
    sg.main()
    if len(_made) != 1:
        raise RuntimeError(f"모델 {len(_made)} 개")
    torch.save(_made[0].state_dict(), os.path.join(REF, f"T_s{a.seed}", "model.pt"))
    print(f"[refit s{a.seed}] 저장 {REF}/T_s{a.seed}/model.pt", flush=True)


if __name__ == "__main__":
    main()
