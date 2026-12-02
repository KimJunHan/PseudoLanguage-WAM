# 신규(2026-12-02): held2 token 의 교사 답 구조 배열 — tools/navsim/epdms92_lang/teacher_answers.py 를 그대로 부르고 사슬 목록만 chains_held2.npz 로 바꾼다(원본 무수정).
#   교체 판정기 언어 특징(langfeat)이 tune 과 같은 함수·같은 교사 색인(교차 배정)으로 계산되게 한다.
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms92_lang"))
import teacher_answers as TA  # noqa: E402

TA.CHAINS = os.path.join(ROOT, "results/navsim_teacher_rerank_20261202/chains_held2.npz")
sys.argv = [sys.argv[0], "--split", "held2", "--out", os.path.join(ROOT, "results/navsim_teacher_rerank_20261202/teacher_ans_held2.npz")]
TA.main()
