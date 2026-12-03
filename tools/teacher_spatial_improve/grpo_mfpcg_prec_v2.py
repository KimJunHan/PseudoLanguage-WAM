# 수정(2026-12-03): grpo_mfpcg_prec.py 사본 — grpo_mfpcg_v2 를 쓴다(04:54 IndexError 원인 수정).
# 수정(2026-12-02): 새 파일 — grpo_mfpcg.py(무수정, 실행 중) 를 그대로 쓰고 보상만 geo_reward_prec.reward 로 바꾼 군 grpo_prec.
"""시작점 기본값 = MF-PCG 4F SFT 파일럿(같은 카메라 4 프레임 — 속도 근거가 입력에 있음), 행 = train_4F.jsonl.
사전 등록 = docs/teacher_spatial_improve_20261202.md §9 (별도 해시)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo_mfpcg_v2 as G  # noqa: E402  # 수정(2026-12-03): 다중 프레임 영상 자르기 수정판 사용
import geo_reward_prec as RP  # noqa: E402

G.GR.reward = RP.reward     # grpo_mfpcg 가 호출하는 보상 함수만 교체
G.SFT_RUN = G.ROOT / "results/teacher_geom_accuracy_20261201/pilot_4F/train"
G.ROWS = G.ROOT / "results/teacher_geom_accuracy_20261201/mf_data/train_4F.jsonl"

if __name__ == "__main__":
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(reward="geo_reward_prec", W_F1=RP.W_F1, W_POS=RP.W_POS, W_VEL=RP.W_VEL, W_FMT=RP.W_FMT, S_POS=RP.S_POS, S_VEL=RP.S_VEL),
              open(out / "reward_meta.json", "w"), indent=1)
    G.main(argv)
