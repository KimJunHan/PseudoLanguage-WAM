# 수정(2026-11-24): 사용자 지시 "짧은 2단계 시험 판정 — 미리 정한 규칙을 갈래 (0) 대비로 적용" — 새 파일.
"""짧은 2단계 시험(6,000 iter EMA, train 부분집합 평가) 판정.

입력: 갈래마다 tools/nusc_trainsub_eval.py eval 의 <dir>/summary.json. 기준 = 갈래 (0)(증류 없음).
규칙(결과를 보기 전에 고정, 모두 만족해야 통과; Δ = 갈래 − 갈래 (0)):
  검출 mAP Δ ≥ +0.003, 지도 mAP Δ ≥ +0.003, 차선(divider) AP Δ ≥ −0.005, AMOTA(문턱 0.2·재연결 기본 — 고정 설정) Δ ≥ −0.002,
  |추적 점수 중앙값 Δ| ≤ 0.02 (추적 클래스·점수 ≥ 0.2 상자), 계획 L2 avg Δ ≤ +0.005 m (나빠짐 한도).
모든 갈래가 같은 부분집합·같은 체크포인트 시작점·같은 단계(6,000)인지 확인한다(다르면 멈춤).
출력: 표 출력 + --out decision.json(통과 갈래 목록 passing). 종료 코드 0(판정 결과와 무관; 입력 오류면 1).
사용: python tools/nusc_pilot_decide.py --base results/pilot6k/arm0/eval_trainsub --arm 1=<dir> --arm 2=<dir> --arm 3=<dir> --out <json>
"""
import argparse
import json
import os
import sys

RULES = [  # (이름, summary 키, 방향, 한도)
    ("det_mAP", "det_mAP", ">=", 0.003),
    ("map_mAP", "map_mAP", ">=", 0.003),
    ("divider_AP", "divider", ">=", -0.005),
    ("AMOTA", "AMOTA", ">=", -0.002),
    ("score_median", "score_median", "abs<=", 0.02),
    ("L2_avg", "L2_avg", "<=", 0.005),
]
SHOW = ["det_mAP", "NDS", "map_mAP", "ped_crossing", "divider", "boundary", "AMOTA", "AMOTA_raw", "AMOTP", "score_median",
        "score_median_all", "L2_avg", "col_avg"]


def load(d):
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p):
        raise SystemExit(f"없음: {p}")
    return json.load(open(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="갈래 (0) 평가 폴더")
    ap.add_argument("--arm", action="append", default=[], help="<이름>=<평가 폴더> (여러 번)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    B = load(a.base)
    arms = []
    for s in a.arm:
        k, d = s.split("=", 1)
        arms.append((k, load(d)))
    for k, S in arms:
        for f in ("split", "scene_stride", "n", "n_scenes", "tracking_threshold", "tracking_relink"):
            if S[f] != B[f]:
                raise SystemExit(f"갈래 {k} 의 {f}={S[f]} 가 기준 {B[f]} 와 다르다 — 같은 조건이 아니다")
        if S["split"] != "train":
            raise SystemExit("train 부분집합 결과만 판정한다")
    print(f"기준 갈래 (0): {B['checkpoint']}  (train 부분집합 stride {B['scene_stride']}, 표본 {B['n']}, 장면 {B['n_scenes']})")
    head = f"{'지표':<17}{'갈래0':>9}" + "".join(f"{'갈래' + k:>18}" for k, _ in arms)
    print(head)
    for m in SHOW:
        row = f"{m:<17}{B[m]:>9.4f}"
        for _, S in arms:
            row += f"{S[m]:>9.4f}({S[m] - B[m]:+.4f})"
        print(row)
    res = {}
    for k, S in arms:
        checks = []
        for name, key, op, lim in RULES:
            d = S[key] - B[key]
            e = 1e-9   # 부동소수 경계 오차만 허용(한도 값과 정확히 같은 Δ 는 통과)
            ok = d >= lim - e if op == ">=" else (d <= lim + e if op == "<=" else abs(d) <= lim + e)
            checks.append(dict(rule=name, delta=d, op=op, limit=lim, ok=bool(ok)))
        res[k] = dict(checkpoint=S["checkpoint"], passed=all(c["ok"] for c in checks), checks=checks)
    print("\n판정(갈래 (0) 대비, 모두 만족해야 통과):")
    for k, r in res.items():
        fails = [f"{c['rule']} Δ{c['delta']:+.4f} (기준 {c['op']} {c['limit']:+g})" for c in r["checks"] if not c["ok"]]
        print(f"  갈래 {k}: {'통과' if r['passed'] else '탈락'}" + ("" if r["passed"] else " — " + "; ".join(fails)))
    passing = [k for k, r in res.items() if r["passed"]]
    print("통과 갈래:", " ".join(passing) if passing else "(없음)")
    if a.out:
        json.dump(dict(base=B["checkpoint"], rules=[dict(rule=n, key=k, op=o, limit=l) for n, k, o, l in RULES],
                       arms=res, passing=passing), open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
