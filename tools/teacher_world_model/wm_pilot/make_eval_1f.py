# 수정(2026-11-26): 검토 B 반영 — 새 파일. '두 프레임이면 속도가 관측된다' 대조: eval_W 행과 같은 (표본, 캠)을 현재 영상 한 장 + PROMPT_1F 로.
"""출력 data/eval_W1F.jsonl (W 모델로 생성 → eval_wm.py 의 V1 비교). 학습 자료의 14 %(장면 첫 표본)가 이미 한 장 입력이라 분포 안이다."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_pilot"))
import wm_common as W  # noqa: E402

D = ROOT / "results/teacher_world_model_20261126/wm_pilot/data"
n = 0
with open(D / "eval_W1F.jsonl", "w") as f:
    for l in open(D / "eval_W.jsonl"):
        r = json.loads(l)
        r["imgs"] = r["imgs"][-1:]; r["has_prev"] = False
        r["prompt"] = W.build_prompt(r["cam"], False, None)
        f.write(json.dumps(r) + "\n"); n += 1
print(n)
