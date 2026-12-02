# 신규(2026-12-01): 학위논문 그림 청색 팔레트 판 — 사용자 규칙 '그림은 청색 팔레트'. make_report.py 를 고치지 않고
#   소스를 읽어 색 상수만 바꿔 figures() 만 실행한다(데이터·배치·라벨 동일, 표 조각은 만들지 않음). 출력은 같은 경로(docs/figures/eval_20261201/).
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "make_report.py"), encoding="utf-8").read()
MAP = {"#257de0": "#4A90D9",   # LiDAR 토큰 / 폴드 A = 하늘
       "#f47230": "#A9C6EA",   # 레이더 토큰 / 폴드 B = 연한 파랑
       "#00b894": "#0B2E59",   # 언어 최종 / 평균 = 남색
       "#6a4ce2": "#1F5FA8",   # 언어+DN / MCMC SFT = 파랑
       "#ee7fac": "#C9DAF0",   # +C2
       "#f2a600": "#6B8FBF"}   # 게이트 ×0
for a, b in MAP.items():
    assert a in src, a
    src = src.replace(a, b)
src = src.replace('if __name__ == "__main__":\n    main()', "")
g = {"__name__": "make_report_blue", "__file__": os.path.join(HERE, "make_report.py")}
exec(compile(src, "make_report_blue", "exec"), g)
g["figures"](g["collect"]())
print("blue figures:", g["FIG"])
