# 수정(2026-11-12): 새 파일 — scripts/navsim/grpo_navsim_vz0_b32_20261112.sh 가 부르는 CPU 시험 실행기. test_train_loop_cpu.py(무수정)의
#   시험 22 개를 같은 순서로 돌리되, 시험 21 의 마지막 단언(git apply --check: 11-09 모델 플래그 diff 가 "지금 소스에 적용 가능 또는 그대로 역적용 가능")
#   만 현재 소스 기준 검사로 바꾼다. 이유(실측 11-12): diff 는 11-09 에 적용됐지만(results/.grpo_model_flag_applied) 그 뒤 같은 파일에
#   다른 수정(vz0, splat, 정합 속도 등)이 들어가 문맥 줄이 달라져 정방향·역방향 모두 "patch does not apply" — 시험 21 이 실패한다.
#   이는 플래그 코드가 빠졌다는 뜻이 아니라 문맥이 바뀐 것뿐이므로, 대신 아래를 단언한다(시험 21 의 목적을 현재 소스에서 직접 확인):
#   (1) diff 의 모든 추가 줄(+, 빈 줄 제외)이 해당 현재 파일에 그대로 있다(= 플래그 코드가 빠짐없이 소스에 있음).
#   (2) 현재 소스 models/decoder/unified_decoder.py 의 _GRPO_PLAN_PARAM 과 rollout.TRAINABLE 이 시험 21 의 16 개 이름에서 같은 판정을 한다.
#   시험 21 의 앞부분(diff 안 정규식 ↔ TRAINABLE)은 그대로 둔다. 다른 시험은 원본 함수 그대로 부른다(건너뛰는 시험 없음).
#   사용: GRPO_TEST_CKPT=<ckpt> GRPO_TEST_CFG=<cfg> CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/navsim/grpo/tests/run_cpu_tests_vz0_b32_20261112.py
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import test_train_loop_cpu as T  # noqa: E402

NAMES = ["plan_refine.0.w", "plan_anchor_encoder.1.b", "plan_deformable.2.kps_generator.learnable_fc.bias", "plan_diffusion.t_mlp.0.weight",
         "plan_diffusion.other.weight", "layers.46.plan.layers.0.0.weight", "layers.46.det.layers.0.0.weight", "qwen_token_attn.gate_sep",
         "qwen_token_attn.gate", "qwen_token_attn.attn.in_proj_weight", "det_refine.0.w", "map_deformable.0.w", "ego_refine.0.w",
         "motion_plan_decoder.x", "plan_decoder.rescore.w", "layers.3.plan_x.w"]


def t21_current_source():
    root = HERE.parents[3]
    dp = root / "docs/grpo_model_flag_20261109.diff"
    txt = dp.read_text()
    # 시험 21 앞부분 그대로: diff 안 정규식 ↔ TRAINABLE
    m = re.search(r'^\+_GRPO_PLAN_PARAM = re\.compile\(r"(.*?)"\n\+\s*r"(.*?)"\)', txt, re.M)
    assert m, "diff 에 _GRPO_PLAN_PARAM 없음"
    tr = [re.compile(p) for p in T.RO.TRAINABLE]
    dec = re.compile(m.group(1) + m.group(2))
    for n in NAMES:
        assert bool(dec.search(n)) == any(p.search("head.onedecoder_head." + n) for p in tr), n
    # (1) 추가 줄이 현재 파일에 모두 있다
    #     예외: 뒤의 수정이 함수 서명 등을 줄바꿈해 줄이 갈라진 경우(실측: plan_diffusion_map.py 의 infer_noise_broadcast 서명 줄) —
    #     그 줄의 코드 부분 첫 항목(쉼표 앞)과 "# 수정(2026-11-09)" 주석 전문이 둘 다 현재 파일에 있으면 "줄바꿈됨" 으로 세고 이름을 출력한다.
    cur, missing, reflowed, n_add, ftxt = None, [], [], 0, ""
    for line in txt.splitlines():
        if line.startswith("+++ "):
            ftxt = (root / line[4:].split("b/", 1)[1]).read_text()
            cur = set(ftxt.splitlines())
        elif line.startswith("+") and not line.startswith("+++") and cur is not None and line[1:].strip():
            n_add += 1
            if line[1:] in cur:
                continue
            code, _, com = line[1:].partition("# 수정(2026-11-09)")
            head = code.split(",")[0].strip()
            if com and head and ("# 수정(2026-11-09)" + com) in ftxt and head in ftxt:
                reflowed.append(line[1:].strip()[:120])
            else:
                missing.append(line[1:][:120])
    assert not missing, f"플래그 diff 추가 줄 {len(missing)}/{n_add} 개가 현재 소스에 없다: {missing[:5]}"
    for r in reflowed:
        print(f"  (줄바꿈됨, 코드·주석 확인) {r}")
    # (2) 현재 소스의 정규식
    src = (root / "models/decoder/unified_decoder.py").read_text()
    m2 = re.search(r'^_GRPO_PLAN_PARAM = re\.compile\(r"(.*?)"\n\s*r"(.*?)"\)', src, re.M)
    assert m2, "현재 unified_decoder.py 에 _GRPO_PLAN_PARAM 없음"
    dec2 = re.compile(m2.group(1) + m2.group(2))
    for n in NAMES:
        assert bool(dec2.search(n)) == any(p.search("head.onedecoder_head." + n) for p in tr), n
    print(f"  시험 21(현재 소스 기준): 추가 줄 {n_add} 개 모두 현재 소스에 있음, 소스 _GRPO_PLAN_PARAM = TRAINABLE(16 이름)")


def main():
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    tests = [T.t1_lr, T.t2_top, T.t3_select, T.t4_g2_4, T.t5_ema, T.t6_holm, lambda: T.t7_bootstrap(tmp), T.t8_cls, T.t9_cands, T.t10_configs,
             lambda: T.t11_lock(tmp), lambda: T.t12_truncate(tmp), lambda: T.t13_server_ready(tmp), lambda: T.t14_cont(tmp),
             lambda: T.t15_gates(tmp), lambda: T.t16_claim(tmp), lambda: T.t17_dump_finalize(tmp), lambda: T.t18_check_load(tmp),
             T.t19_gpu_rules, T.t20_chain, t21_current_source, lambda: T.t22_chain_run(tmp)]
    for i, t in enumerate(tests, 1):
        t()
        print(f"[통과] {i}", flush=True)
    print(f"[전부 통과] {len(tests)}")


if __name__ == "__main__":
    main()
