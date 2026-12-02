# 수정(2026-11-26): 사용자 결정 "통합 세계 모델 교사 캐시 → 학생 재학습" — wmv2 config 가 기준(LaQ-AD 최종 레시피)과
#   허용한 차이만 갖는지 병합 config 전체를 비교하는 CPU 검사. 새 파일. 하나라도 어긋나면 종료 코드 1.
"""비교 방식: 두 병합 config 를 경로→값으로 펼친다(dict 는 키, dict 가 든 list 는 번호, 나머지 list 는 한 값).
허용 차이 = (a) 교사 로더(LoadTeacherCacheNusc) 항목 — 따로 정확한 값 검사, (b) 아래 표의 경로 — 기대 값과 같아야 한다.
그 밖의 경로가 하나라도 다르면 실패. 상위 변수(teacher_*·train_pipeline 등 config 안 보조 변수)는 비교에서 뺀다(파이프라인 자체를 비교하므로)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from mmcv import Config  # noqa: E402

V2 = "configs/nuscenes/v2_teacher"
W = "configs/nuscenes/wmv2"
F8 = ["context", "detection", "tracking", "motion", "map", "plan", "action", "wm_objects"]
META7 = dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
WM_LOADER = dict(type="LoadTeacherCacheNusc", cache_root="data/nuscenes/laq_cache_wm", folders=F8, hidden_dim=1536, expect_lens=None,
                 meta_expect={**{f: META7 for f in F8[:7]},
                              "wm_objects": dict(hidden_dim=1536, layer=18, pool="line_mean_l18", teacher_chain_verified=True)})
REF_LOADER = dict(type="LoadTeacherCacheNusc", cache_root="data/nuscenes/laq_cache", folders=F8[:7], hidden_dim=1536, expect_lens=None,
                  meta_expect={f: META7 for f in F8[:7]})
AUX = {"teacher_cache_root", "teacher_folders", "teacher_expect_lens", "teacher_meta_expect", "qwen_cache_dir", "teacher_loader",
       "train_pipeline", "test_pipeline", "batch_size", "cumulative_iters", "num_gpus", "num_iters_per_epoch", "num_epochs", "sft_lr"}
QTA = "model.head.onedecoder_head.qwen_token_attn"
COMMON = {f"{QTA}.num_token_types": 8, f"{QTA}.token_type_names": F8, "model.qwen_cache_dir": "data/nuscenes/laq_cache_wm"}


def flat(x, p="", out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for k in x:
            flat(x[k], f"{p}.{k}" if p else str(k), out)
    elif isinstance(x, (list, tuple)) and any(isinstance(e, dict) for e in x):
        for i, e in enumerate(x):
            flat(e, f"{p}[{i}]", out)
    else:
        out[p] = list(x) if isinstance(x, tuple) else x
    return out


def norm(v):
    if isinstance(v, (list, tuple)):
        return [norm(e) for e in v]
    if isinstance(v, dict):
        return {k: norm(e) for k, e in v.items()}
    return v


def compare(name, wcfg, rcfg, expect, extra_meta=None):
    w, r = Config.fromfile(wcfg), Config.fromfile(rcfg)
    wd, rd = w._cfg_dict.to_dict(), r._cfg_dict.to_dict()
    bad = []
    # (a) 교사 로더: 세 파이프라인 모두 정확히 1 개, wm 쪽은 WM_LOADER, 기준 쪽은 REF_LOADER. 위치(번호)도 같아야 한다.
    for split in ("train", "val", "test"):
        pw, pr = wd["data"][split]["pipeline"], rd["data"][split]["pipeline"]
        iw = [i for i, s in enumerate(pw) if s["type"] == "LoadTeacherCacheNusc"]
        ir = [i for i, s in enumerate(pr) if s["type"] == "LoadTeacherCacheNusc"]
        if len(iw) != 1 or iw != ir:
            bad.append(f"data.{split}.pipeline 교사 로더 위치 {iw} vs 기준 {ir}")
            continue
        if norm(pw[iw[0]]) != norm(WM_LOADER):
            bad.append(f"data.{split} wm 로더 값 {pw[iw[0]]}")
        if norm(pr[ir[0]]) != norm(REF_LOADER):
            bad.append(f"data.{split} 기준 로더 값이 예상과 다르다 {pr[ir[0]]}")
        pw[iw[0]] = pr[ir[0]] = "<teacher_loader>"
        if extra_meta and split == "train":   # 스트림 그룹 판: Collect meta_keys 끝에 stream_group 추가가 기대 차이
            cw = [s for s in pw if isinstance(s, dict) and s["type"] == "Collect"][0]
            cr = [s for s in pr if isinstance(s, dict) and s["type"] == "Collect"][0]
            want = list(cr["meta_keys"]) + ([] if "stream_group" in cr["meta_keys"] else ["stream_group"])
            if extra_meta == "add" and list(cw["meta_keys"]) != want:
                bad.append(f"train meta_keys {cw['meta_keys']} != {want}")
            cw["meta_keys"] = cr["meta_keys"]
    for k in AUX:
        wd.pop(k, None); rd.pop(k, None)
    fw, fr = flat(wd), flat(rd)
    for k, v in {**COMMON, **expect}.items():
        if norm(fw.get(k, "<없음>")) != norm(v):
            bad.append(f"{k}: wm={fw.get(k, '<없음>')!r} 기대 {v!r}")
        fw.pop(k, None); fr.pop(k, None)
    for k in sorted(set(fw) | set(fr)):
        if norm(fw.get(k, "<없음>")) != norm(fr.get(k, "<없음>")):
            bad.append(f"허용 안 된 차이 {k}: wm={fw.get(k, '<없음>')!r} 기준={fr.get(k, '<없음>')!r}")
    print(f"[{'OK' if not bad else 'FAIL'}] {name}  ({wcfg} vs {rcfg})")
    for b in bad[:30]:
        print("     ", b)
    return not bad


def sched1(N, G):
    it = 439 * G
    return {"run_name": f"hipad_nusc_laq_wmv2_stage1_e3_nuim_ddp{N}", "runner.max_iters": it * 100,
            "checkpoint_config.interval": it, "evaluation.interval": it, "optimizer_config.cumulative_iters": G,
            "lr_config.warmup_iters": 500 * G, "custom_hooks[0].update_every": G, "data.num_stream_groups": G,
            "model.head.onedecoder_head.num_stream_groups": G}


def sched2(N, G):
    return {"run_name": f"hipad_nusc_laq_wmv2_stage2_e3_nuim_ddp{N}", "load_from": "./results/hipad_nusc_laq_wmv2_stage1_final_ema.pth",
            "runner.max_iters": 35160 * G // 6, "checkpoint_config.interval": 3516 * G // 6, "evaluation.interval": 3516 * G // 6,
            "optimizer_config.cumulative_iters": G, "lr_config.warmup_iters": 3000 * G // 6, "custom_hooks[0].update_every": G,
            "data.num_stream_groups": G, "model.head.onedecoder_head.num_stream_groups": G,
            **({"backbone_cp_non_reentrant": True, "seed_rank_offset": True} if N > 1 else {})}


def main():
    ok = True
    ref1 = f"{V2}/stage1/train_e3_nuim_ddp4.py"
    ok &= compare("1단계 GPU 4", f"{W}/stage1/train_ddp4.py", ref1, {"run_name": "hipad_nusc_laq_wmv2_stage1_e3_nuim_ddp4"})
    for N, G in ((2, 2), (1, 4)):
        ok &= compare(f"1단계 GPU {N}(누적 {G})", f"{W}/stage1/train_ddp{N}.py", ref1, sched1(N, G), extra_meta="add")
    ref2 = f"{V2}/stage2/train_e3_nuim.py"
    for N, G in ((1, 6), (2, 3), (3, 2)):
        ok &= compare(f"2단계 GPU {N}(누적 {G})", f"{W}/stage2/train_ddp{N}.py", ref2, sched2(N, G))
    ok &= compare("2단계 평가", f"{W}/stage2/test.py", f"{V2}/stage2/test_e3_nuim.py", {"run_name": "hipad_nusc_laq_wmv2_stage2_e3_nuim"})
    ok &= compare("MCMC SFT", f"{W}/mcmc_sft/sft_mcmc.py", f"{V2}/stage2/mcmc_sft/sft_mcmc.py",
                  {"run_name": "hipad_nusc_laq_wmv2_stage3_sft_mcmc", "load_from": "./results/hipad_nusc_laq_wmv2_stage2_final_ema.pth",
                   "data.train.plan_sft_target_file": "results/mcmc_sft/wmv2_e3_nuim_v23/targets_mcmc.npz"})
    # 실효 배치·lr 산술(optimizer step 당 표본 수, 총 step 수)
    for p, n, want_b, want_s in [(f"{W}/stage1/train_ddp{N}.py", N, 64, 43900) for N in (4, 2, 1)] + \
                                [(f"{W}/stage2/train_ddp{N}.py", N, 48, 5860) for N in (1, 2, 3)] + [(f"{W}/mcmc_sft/sft_mcmc.py", 1, 48, 1172)]:
        c = Config.fromfile(p)
        G = c.optimizer_config.cumulative_iters
        b, s = c.data.samples_per_gpu * n * G, c.runner.max_iters / G
        good = b == want_b and s == want_s and c.data.num_stream_groups == G and c.custom_hooks[0].update_every == G
        print(f"[{'OK' if good else 'FAIL'}] 산술 {p}: GPU {n} × batch {c.data.samples_per_gpu} × 누적 {G} = {b} (기대 {want_b}), "
              f"step {s:.0f} (기대 {want_s}), lr {c.optimizer.lr}")
        ok &= good
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
