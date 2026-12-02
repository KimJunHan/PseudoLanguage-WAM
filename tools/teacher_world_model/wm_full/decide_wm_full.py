# 수정(2026-11-26): 통합 본 교사 사용 규칙(docs/diffusion_world_model_2b_plan_20261126.md §8.2, 측정 전 등록)을 기계적으로 적용 — 새 파일(CPU).
"""입력(모두 있어야 판정; 없으면 종료 코드 2 = 아직):
  W   : results/teacher_world_model_20261126/wm_pilot/eval_W_only.json  verdict_W.PASS
  WA  : results/teacher_world_model_20261126/wm_pilot/eval.json         verdict_WA.PASS (W 불통과로 WA 가 안 돌았으면 없음 → W 불통과 판정만으로 충분)
  PCG v2 보호 조건 : results/teacher2b_geom_20261126/pcgv2/q2b_v2/eval.json  guards.pass_
출력 results/teacher_world_model_20261126/wm_full/decision.json = {PASS, fmt(v2|v1), wa(bool), inputs}. 종료 코드 0 = 판정 끝(PASS 여부는 파일).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
F_W = ROOT / "results/teacher_world_model_20261126/wm_pilot/eval_W_only.json"
F_WA = ROOT / "results/teacher_world_model_20261126/wm_pilot/eval.json"
F_PV2 = ROOT / "results/teacher2b_geom_20261126/pcgv2/q2b_v2/eval.json"
OUT = ROOT / "results/teacher_world_model_20261126/wm_full/decision.json"


def load(p, *keys):
    try:
        d = json.load(open(p))
    except json.JSONDecodeError:   # 검토 1: 채점기가 원자적 쓰기가 아님 — 쓰는 중인 파일은 '아직'(종료 2)
        sys.exit(2)
    for k in keys:
        d = d[k]
    return bool(d)


def undecidable(why):
    """검토 1: 입력이 영영 생기지 않는 경우 — 불통과로 적지 않고 '판정 불가'(종료 3)로 멈춘다."""
    json.dump(dict(PASS=None, undecidable=why), open(str(OUT) + ".undecidable.json", "w"), indent=1, ensure_ascii=False)
    print("판정 불가:", why); sys.exit(3)


def main():
    import subprocess
    alive = lambda pat: subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0  # noqa: E731
    if not F_W.exists():
        if not alive("^bash scripts/teacher_world_model/run_wm_pilot.sh"):
            undecidable("W 사전 시험이 판정 파일 없이 끝남")
        sys.exit(2)
    w = load(F_W, "verdict_W", "PASS")
    if not w:
        dec = dict(PASS=False, reason="W 사전 시험 불통과 — 기동·사용 안 함", W=False)
    else:
        if not F_WA.exists() and not alive("^bash scripts/teacher_world_model/run_wm_pilot.sh"):
            undecidable("W 통과 뒤 WA 판정 파일 없이 사전 시험이 끝남")
        if not F_PV2.exists() and not alive("run_pilot_v2.sh"):
            undecidable("PCG v2 시험판이 eval.json 없이 끝남(STOP·DEVICE_LOST·실패)")
        if not F_WA.exists() or not F_PV2.exists():
            sys.exit(2)
        wa = load(F_WA, "verdict_WA", "PASS")
        pv2 = load(F_PV2, "guards", "pass_")
        dec = dict(PASS=True, W=True, WA=wa, PCGv2_guards=pv2, fmt="v2" if pv2 else "v1", wa=wa,
                   reason=("통합 v2" if pv2 else "PCG v2 보호 조건 불통과 → W 가 검증한 v1 줄 형식 + W 접미사") + (" + WA 조건 드롭아웃" if wa else " (조건 없음 W)"))
    dec["inputs"] = {str(p.relative_to(ROOT)): p.exists() for p in (F_W, F_WA, F_PV2)}
    json.dump(dec, open(str(OUT) + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(str(OUT) + ".tmp", OUT)
    print(json.dumps(dec, ensure_ascii=False))


if __name__ == "__main__":
    main()
