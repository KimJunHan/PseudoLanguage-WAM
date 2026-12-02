# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. configs/nuscenes/dn_final/* 의 병합 config 를
#   기준(LaQ-AD 최종 체인 config, 또는 같은 묶음의 GPU 4/1 장 판)과 경로 단위로 비교해 허용한 차이 말고 다른 값이 하나라도 있으면 실패한다.
#   실행: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_dn/check_dn_final_configs.py
import re
import sys

from mmcv import Config

V = "configs/nuscenes/v2_teacher"
D = "configs/nuscenes/dn_final"
DN_KEYS = {"model.head.onedecoder_head.type", "model.head.onedecoder_head.det_denoising",
           "model.head.onedecoder_head.det_instance_bank.type", "model.head.onedecoder_head.det_sampler.type",
           "model.head.onedecoder_head.det_sampler.num_dn_groups", "model.head.onedecoder_head.det_sampler.num_temp_dn_groups",
           "custom_imports"}
ACC_KEYS = {"cumulative_iters", "num_gpus", "num_iters_per_epoch", "runner", "checkpoint_config", "evaluation",
            "optimizer_config", "lr_config", "custom_hooks", "num_stream_groups", "data.num_stream_groups",
            "model.head.onedecoder_head.num_stream_groups", "data.train.pipeline", "train_pipeline",
            "backbone_cp_non_reentrant", "seed_rank_offset"}
NOTEACHER = {"teacher_cache_root", "teacher_folders", "teacher_meta_expect", "teacher_loader", "qwen_cache_dir",
             "model.qwen_cache_dir", "model.head.onedecoder_head.qwen_token_attn", "train_pipeline", "test_pipeline",
             "data.train.pipeline", "data.val.pipeline", "data.test.pipeline"}
NAME = {"run_name", "load_from", "work_dir", "filename"}


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}.{k}" if p else k))
        if not d:
            out[p] = {}
    else:
        out[p] = d
    return out


def load(p):
    c = Config.fromfile(p)
    return flat(c._cfg_dict.to_dict())


def diff(a, b):
    ka, kb = set(a), set(b)
    keys = {k for k in ka | kb if (k in ka) != (k in kb) or repr(a.get(k)) != repr(b.get(k))}
    return keys


def covered(k, allowed):
    return any(k == x or k.startswith(x + ".") for x in allowed)


def check(new, ref, allowed, extra_assert=None):
    a, b = load(new), load(ref)
    bad = sorted(k for k in diff(a, b) if not covered(k, allowed))
    ok = not bad
    if ok and extra_assert:
        ok = extra_assert(a, b)
    print(f"{'PASS' if ok else 'FAIL'} {new}  vs  {ref}" + (f"\n   허용 밖 차이: {bad[:20]}" if bad else ""))
    return ok


def pipe_types(pl):
    return [t["type"] for t in pl]


def acc_ok(n, g, stage):
    def f(a, b):
        tot = {1: 43900 * 4 // 4, 2: 43900}
        if stage == 1:
            ok = (a["optimizer_config.cumulative_iters"] == g and a["runner.max_iters"] == 43900 * g
                  and a["lr_config.warmup_iters"] == 500 * g and a["data.num_stream_groups"] == g
                  and a["data.samples_per_gpu"] == 16 and a["custom_hooks"][0]["update_every"] == g
                  and "stream_group" in a["data.train.pipeline"][-1]["meta_keys"]
                  and pipe_types(a["data.train.pipeline"]) == pipe_types(b["data.train.pipeline"])
                  and a["data.train.pipeline"][-1]["keys"] == b["data.train.pipeline"][-1]["keys"])
        else:
            ok = (a["optimizer_config.cumulative_iters"] == g and a["runner.max_iters"] == 35160 * g // 6
                  and a["data.num_stream_groups"] == g and a["custom_hooks"][0]["update_every"] == g)
        if not ok:
            print("   누적 등가 검사 실패")
        return ok
    return f


def noteacher_ok(a, b):
    ok = a["model.head.onedecoder_head.qwen_token_attn"] is None and a["model.qwen_cache_dir"] is None
    for k in ("data.train.pipeline", "data.val.pipeline", "data.test.pipeline"):
        if k not in a:
            continue
        ta = [t for t in pipe_types(b[k]) if t != "LoadTeacherCacheNusc"]
        ok &= pipe_types(a[k]) == ta
        kb = [x for x in b[k][-1]["keys"] if not x.startswith("qwen_")]
        ok &= a[k][-1]["keys"] == kb and a[k][-1]["meta_keys"] == b[k][-1]["meta_keys"]
    if not ok:
        print("   교사 제거 검사 실패(파이프라인 = 기준 − 교사 로더, keys = 기준 − qwen_*, meta_keys 같음)")
    return ok


def main():
    r = []
    S1, S2, S3 = f"{V}/stage1/train_e3_nuim_ddp4.py", f"{V}/stage2/train_e3_nuim.py", f"{V}/stage2/mcmc_sft/sft_mcmc.py"
    T = f"{V}/stage2/test_e3_nuim.py"
    # 언어 + DN
    r.append(check(f"{D}/lang/stage1/train_ddp4.py", S1, DN_KEYS | NAME,
                   lambda a, b: a["model.head.onedecoder_head.det_denoising.enabled"] is True))
    for n, g in ((2, 2), (1, 4)):
        r.append(check(f"{D}/lang/stage1/train_ddp{n}.py", f"{D}/lang/stage1/train_ddp4.py", ACC_KEYS | NAME, acc_ok(n, g, 1)))
    r.append(check(f"{D}/lang/stage2/train_ddp1.py", S2, NAME))
    for n in (2, 3):
        r.append(check(f"{D}/lang/stage2/train_ddp{n}.py", f"{D}/lang/stage2/train_ddp1.py", ACC_KEYS | NAME, acc_ok(n, 6 // n, 2)))
    r.append(check(f"{D}/lang/mcmc_sft/sft_mcmc.py", S3, NAME | {"data.train.plan_sft_target_file"}))
    # 교사 없는 기준(nodn / dn)
    r.append(check(f"{D}/base/stage1/train_nodn_ddp4.py", S1, NOTEACHER | NAME, noteacher_ok))
    r.append(check(f"{D}/base/stage1/train_dn_ddp4.py", f"{D}/base/stage1/train_nodn_ddp4.py", DN_KEYS | NAME))
    for arm in ("nodn", "dn"):
        for n, g in ((2, 2), (1, 4)):
            r.append(check(f"{D}/base/stage1/train_{arm}_ddp{n}.py", f"{D}/base/stage1/train_{arm}_ddp4.py", ACC_KEYS | NAME, acc_ok(n, g, 1)))
        r.append(check(f"{D}/base/stage2/train_{arm}_ddp1.py", S2, NOTEACHER | NAME, noteacher_ok))
        for n in (2, 3):
            r.append(check(f"{D}/base/stage2/train_{arm}_ddp{n}.py", f"{D}/base/stage2/train_{arm}_ddp1.py", ACC_KEYS | NAME, acc_ok(n, 6 // n, 2)))
        r.append(check(f"{D}/base/mcmc_sft/sft_mcmc_{arm}.py", S3, NOTEACHER | NAME | {"data.train.plan_sft_target_file"}, noteacher_ok))
    r.append(check(f"{D}/base/stage2/test.py", T, NOTEACHER | NAME, noteacher_ok))
    # 언어 + DN 과 교사 없는 기준 + DN 의 차이 = 교사 제거뿐(DN 값 같음)
    r.append(check(f"{D}/base/stage1/train_dn_ddp4.py", f"{D}/lang/stage1/train_ddp4.py", NOTEACHER | NAME))
    # 음성 대조: lr 을 바꾼 config 는 잡아야 한다
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=f"{D}/lang/stage1", delete=False) as f:
        f.write('_base_ = ["./train_ddp4.py"]\noptimizer = dict(lr=5e-4)\n')
    try:
        a, b = load(f.name), load(S1)
        neg = [k for k in diff(a, b) if not covered(k, DN_KEYS | NAME)]
        print(f"{'PASS' if neg else 'FAIL'} 음성 대조(lr 변경 감지: {neg})")
        r.append(bool(neg))
    finally:
        os.unlink(f.name)
    print("ALL PASS" if all(r) else "SOME FAIL")
    sys.exit(0 if all(r) else 1)


if __name__ == "__main__":
    main()
