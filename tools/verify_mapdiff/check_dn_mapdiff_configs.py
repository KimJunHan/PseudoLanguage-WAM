# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. configs/nuscenes/dn_final/lang_mapdiff/ 의 병합 config 를
#   언어 + DN 갈래 config(configs/nuscenes/dn_final/lang/)와 경로 단위로 비교해, 허용한 차이(정제기 키 · 시작 가중치/이름 · 미세 조정 일정/lr)
#   말고 다른 값이 하나라도 있으면 실패한다. 비교 함수는 tools/verify_dn/check_dn_final_configs.py 의 것을 그대로 쓴다.
#   실행: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_mapdiff/check_dn_mapdiff_configs.py
import os
import sys
import tempfile

sys.path.insert(0, os.getcwd())
from tools.verify_dn.check_dn_final_configs import load, diff, covered  # noqa: E402

L = "configs/nuscenes/dn_final/lang"
M = "configs/nuscenes/dn_final/lang_mapdiff"
GATE = "configs/nuscenes/v2_teacher/stage1/map_diff_gate/arm_lang.py"
GATE_T = "configs/nuscenes/v2_teacher/stage1/map_diff_gate/test_lang.py"
TEST = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
H = "model.head.onedecoder_head"
NAME = {"run_name", "load_from"}
FT = {"ft_epochs", "ft_iters", "optimizer.lr", "lr_config.warmup_iters", "runner.max_iters",
      "checkpoint_config.interval", "evaluation.interval"}
REF = {"map_refiner", "map_refiner_loss", f"{H}.map_refiner", f"{H}.map_refiner_loss", f"{H}.type", "custom_imports.imports"}
REF1 = REF | {f"{H}.map_refiner_fresh_init", "optimizer.paramwise_cfg.custom_keys.map_refiner"}
R = []


def check(name, new, ref, allowed, extra=None):
    a, b = load(new), load(ref)
    d = diff(a, b)
    bad = sorted(k for k in d if not covered(k, allowed))
    ok = not bad
    msg = ""
    if ok and extra:
        ok, msg = extra(a, b, d)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {new} vs {ref}" + (f"\n   허용 밖 차이: {bad[:20]}" if bad else "") + (f"\n   {msg}" if msg else ""))
    R.append(ok)
    return a, b


def exact(want):
    def f(a, b, d):
        got = {k: a.get(k) for k in want}
        ok = all(repr(got[k]) == repr(v) for k, v in want.items())
        return ok, ("" if ok else f"값 불일치 {[(k, got[k], v) for k, v in want.items() if repr(got[k]) != repr(v)]}")
    return f


def refiner_same_as_gate(a, gate):
    g = load(gate)
    ka = {k[len(H) + 1:]: v for k, v in a.items() if k.startswith(f"{H}.map_refiner")}
    kg = {k[len(H) + 1:]: v for k, v in g.items() if k.startswith(f"{H}.map_refiner")}
    ka.pop("map_refiner_fresh_init", None)
    return ka == kg


def main():
    # (1) 대조 C 미세 조정 = 언어 + DN 1단계(ddp1) − 시작 가중치/이름 − 미세 조정 일정·lr
    check("C1 대조 미세 조정", f"{M}/stage1/ft_control_ddp1.py", f"{L}/stage1/train_ddp1.py", NAME | FT, exact({
        "load_from": "./results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth", "optimizer.lr": 4e-5,
        "runner.max_iters": 10536, "lr_config.warmup_iters": 400, "checkpoint_config.interval": 1756,
        f"{H}.type": "SparseOneDecoderDN", "optimizer_config.cumulative_iters": 4, "data.samples_per_gpu": 16}))
    # (2) 처리 T 미세 조정 = C + 정제기 키만
    a, _ = check("T1 처리 미세 조정", f"{M}/stage1/ft_refiner_ddp1.py", f"{M}/stage1/ft_control_ddp1.py", REF1 | {"run_name"}, exact({
        f"{H}.type": "SparseOneDecoderDNMapDiff", f"{H}.map_refiner_fresh_init": True,
        "optimizer.paramwise_cfg.custom_keys.map_refiner.lr_mult": 10.0, "optimizer.paramwise_cfg.custom_keys.img_backbone.lr_mult": 0.5,
        "custom_imports.imports": ["tools.det_dn_register", "tools.map_diffusion_dn_register"]}))
    ok = refiner_same_as_gate(a, GATE); print(f"{'PASS' if ok else 'FAIL'} T1 정제기 설정 = 관문 arm_lang.py"); R.append(ok)
    # (3) 2단계
    check("C2 대조 2단계", f"{M}/stage2/train_control_ddp1.py", f"{L}/stage2/train_ddp1.py", NAME,
          exact({"load_from": "./results/hipad_nusc_dnfinal_lang_ftctl_stage1_final_ema.pth"}))
    a, _ = check("T2 처리 2단계", f"{M}/stage2/train_refiner_ddp1.py", f"{M}/stage2/train_control_ddp1.py", REF | NAME, exact({
        "load_from": "./results/hipad_nusc_dnfinal_lang_mapdiff_stage1_final_ema.pth", f"{H}.type": "SparseOneDecoderMapDiff",
        f"{H}.map_refiner_fresh_init": None,
        "custom_imports.imports": ["tools.plan_diffusion_map_register", "tools.map_diffusion_register"]}))
    ok = refiner_same_as_gate(a, GATE); print(f"{'PASS' if ok else 'FAIL'} T2 정제기 설정 = 관문"); R.append(ok)
    # (4) MCMC SFT
    TGT = "data.train.plan_sft_target_file"
    check("C3 대조 SFT", f"{M}/mcmc_sft/sft_control.py", f"{L}/mcmc_sft/sft_mcmc.py", NAME | {TGT}, exact({
        "load_from": "./results/hipad_nusc_dnfinal_lang_ftctl_stage2_final_ema.pth",
        TGT: "results/mcmc_sft/dnfinal_lang_ftctl_v23/targets_mcmc.npz"}))
    a, _ = check("T3 처리 SFT", f"{M}/mcmc_sft/sft_refiner.py", f"{M}/mcmc_sft/sft_control.py", REF | NAME | {TGT}, exact({
        "load_from": "./results/hipad_nusc_dnfinal_lang_mapdiff_stage2_final_ema.pth", f"{H}.map_refiner_fresh_init": None,
        TGT: "results/mcmc_sft/dnfinal_lang_mapdiff_v23/targets_mcmc.npz"}))
    ok = refiner_same_as_gate(a, GATE); print(f"{'PASS' if ok else 'FAIL'} T3 정제기 설정 = 관문"); R.append(ok)
    # (5) 평가: T = 언어 최종 평가 config + 정제기 키만(C·언어 + DN 은 TEST 그대로)
    a, _ = check("TT 처리 평가", f"{M}/test_refiner.py", TEST, REF | NAME, exact({f"{H}.map_refiner_fresh_init": None}))
    ok = refiner_same_as_gate(a, GATE_T); print(f"{'PASS' if ok else 'FAIL'} TT 평가 정제기 설정 = 관문 평가 config"); R.append(ok)
    # (6) 음성 대조: 정제기 밖 값(예: 손실 가중치)을 바꾼 config 는 잡혀야 한다
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=f"{M}/stage1", delete=False) as f:
        f.write('_base_ = ["./ft_refiner_ddp1.py"]\noptimizer = dict(weight_decay=0.01)\n')
    try:
        neg = [k for k in diff(load(f.name), load(f"{M}/stage1/ft_control_ddp1.py")) if not covered(k, REF1 | {"run_name"})]
        print(f"{'PASS' if neg else 'FAIL'} 음성 대조(weight_decay 변경 감지: {neg})"); R.append(bool(neg))
    finally:
        os.unlink(f.name)
    print("ALL PASS" if all(R) else "SOME FAIL")
    sys.exit(0 if all(R) else 1)


if __name__ == "__main__":
    main()
