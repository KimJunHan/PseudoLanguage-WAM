# 신규(2026-12-01): B2D GGS 관문 config 생성기 — 현재는 "붙는지 검사"만 하고 config 는 쓰지 않는다(초안).
#   NAVSIM tools/navsim/ggs/make_cfgs.py 는 mf 군(SparseOneDecoderMeanFlow + PlanMeanFlowHead) config 를 읽어 GGS 부분만 고친다.
#   B2D 최종 모델(GRPO full_s0 EMA = configs/b2d/v2_teacher/stage2/test_e3_nuim.py + results/b2d_grpo_20261112/runs/full_s0/final_ema.pth,
#   GRPO 학습 모델 config = configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py)에는 그 기준이 없다. 이 도구는 두 config 를 mmcv 로 읽어
#   SparseOneDecoderMeanFlow(models/decoder/noise_t/plan_meanflow.py __init__)·GGS 디코더(ggs_decoder.py)의 전제 조건을 하나씩 검사하고
#   막는 항목을 json 으로 남긴다. 모든 조건이 통과하기 전에는 configs/b2d/ggs_20261201/ 을 만들지 않는다(미검증 config 금지).
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/ggs/make_cfgs_b2d.py [--out results/ggs_b2d_20261201/feasibility_b2d.json]
import argparse
import json
import sys

from mmcv import Config

CFGS = {"final_test": "configs/b2d/v2_teacher/stage2/test_e3_nuim.py",
        "grpo_model": "configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py"}
CKPT = "results/b2d_grpo_20261112/runs/full_s0/final_ema.pth"
AGENT_PLAN_KEYS = ("plan_speed_5hz", "plan_spat_2m")   # hipad_b2d_agent.run_step 의 PID 입력(종 = 속도 구간 5 Hz, 횡 = 공간 2 m)


def check(cfg):
    od = cfg.model.head.onedecoder_head
    # 디코더는 self.plan_anchor_types = self.plan_instance_bank.anchor_types (models/decoder/unified_decoder.py:317)
    pat = [tuple(t) if not isinstance(t, str) else t for t in od.plan_instance_bank.get("anchor_types", [])]
    ref = tuple(od.get("plan_anchor_refer", ()))
    pd = od.get("plan_diffusion")
    items = [
        dict(name="decoder_type", need="SparseOneDecoderMeanFlow 계열", have=od.type, ok=od.type.startswith("SparseOneDecoderMeanFlow"),
             where="plan_meanflow.py:216 (클래스), ggs_decoder.py:105"),
        dict(name="plan_anchor_types", need="[('temp','2hz')]", have=[list(t) if isinstance(t, tuple) else t for t in pat],
             ok=pat == [("temp", "2hz")], where="plan_meanflow.py:226-227 ValueError (값 출처 unified_decoder.py:317)"),
        dict(name="plan_anchor_refer", need="('temp','2hz')", have=list(ref), ok=ref == ("temp", "2hz"), where="plan_meanflow.py:226"),
        dict(name="plan_diffusion", need="있음(사전 분포·정규화)", have=None if pd is None else pd.get("type"), ok=pd is not None,
             where="plan_meanflow.py:228-229"),
        dict(name="qwen_token_attn", need="있음(교사 슬롯 사영)", have=od.get("qwen_token_attn") is not None,
             ok=od.get("qwen_token_attn") is not None, where="ggs_decoder.py:115-116"),
        dict(name="norm_frame", need="ggs_teacher 는 ego x 전방·y 왼쪽 가정(지도 Gaussian x = 0/10/20 m)",
             have=None if pd is None else dict(norm_scale=list(pd["norm_scale"]), norm_offset=list(pd["norm_offset"]),
                                                frame="B2D 라이다 x 오른쪽·y 전방"),
             ok=False, where="ggs_teacher.py teacher_gaussians 지도 부분(mx = LANE_Y), ggs_decoder.py projection_mat(라이다→영상)"),
    ]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ggs_b2d_20261201/feasibility_b2d.json")
    a = ap.parse_args()
    rep = {}
    for k, p in CFGS.items():
        cfg = Config.fromfile(p)
        rep[k] = dict(config=p, items=check(cfg))
    rep["ckpt"] = CKPT
    rep["agent_control_outputs"] = list(AGENT_PLAN_KEYS)
    rep["agent_note"] = ("폐쇄루프 PID 는 temp 2hz 를 쓰지 않는다(hipad_b2d_agent.run_step: plan_speed_5hz·plan_spat_2m). "
                         "temp 2hz 전용 MeanFlow 를 붙여도 폐쇄루프 제어에는 닿지 않는다 — 에이전트 사본에서 제어 입력을 바꾸거나 MeanFlow 를 "
                         "spat 2m·speed 5hz 앵커로 일반화해야 한다.")
    blockers = [f"{k}:{it['name']}" for k in CFGS for it in rep[k]["items"] if not it["ok"]]
    rep["blockers"] = blockers
    rep["configs_written"] = False
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    if blockers:
        print(f"\nB2D GGS config 를 만들지 않음 — 막는 항목 {len(blockers)}: {blockers}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
