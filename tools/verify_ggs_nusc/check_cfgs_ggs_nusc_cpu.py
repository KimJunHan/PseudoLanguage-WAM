# 신규(2026-12-01): GGS-N(nuScenes) config CPU 검사 — docs/ggs_nusc_b2d_prep_20261201.md §3. GPU 안 씀. NAVSIM tools/verify_ggs/check_cfgs_ggs_cpu.py 와 같은 방식.
#   (0) 기준 학습 config(mcmc_sft/sft_mcmc.py)가 '이전 언어 최종' 실제 실행 config(결과 폴더에 저장된 사본)와 같은지(다른 경로 목록).
#   (1) 16 개 config 적재. (2) none 군 = 기준 + 허용 경로(MeanFlow 머리·시작 가중치·동결 hook·EMA·길이·겹 ann_file·run_name)뿐.
#   (3) GGS 군 = 같은 시드 none 군 + GGS 경로(형·GGS 인자·로더·Collect 추가분·등록 모듈)뿐. 교사 출처가 군과 맞는지.
#   (4) 평가 config: none = 배포 평가 config + MeanFlow·겹 B ann_file 뿐, GGS = test_none + GGS 경로뿐, val/test ann_file = 겹 B(val 금지).
#   (5) 모델 빌드(CPU): 추가 매개변수 = plan_meanflow.*(none) / plan_meanflow.ggs_*(GGS) 뿐이고 모두 학습 대상, 그 밖 학습/동결 집합 = 기준(인지 고정 hook),
#       교사 사영 동결, 시작 가중치 적재 시 빠진 키 = plan_meanflow.* 뿐·남는 키 없음, 평가 빌드 키 = 학습 빌드 키.
#   사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_ggs_nusc/check_cfgs_ggs_nusc_cpu.py
import copy
import importlib
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tools", "verify_ggs"))
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from check_cfgs_ggs_cpu import GGS_KEYS, diff, strip_pipeline  # noqa: E402  (NAVSIM 검사 함수 — 읽기·import 만)

torch.set_num_threads(min(8, os.cpu_count() or 1))
D = "configs/nuscenes/v2_teacher/ggs_20261201"
TRAIN_SRC = "configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_mcmc.py"
TEST_SRC = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
FROZEN_SRC = "configs/nuscenes/v2_teacher/stage2/train_e3_nuim_frozen_percep.py"
RUN_CFG = "results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s{s}/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_sft_mcmc.py"
ANN_A = "results/ggs_nusc_20261201/infos/nuscenes_infos_ggsA_train.pkl"
ANN_B = "results/ggs_nusc_20261201/infos/nuscenes_infos_ggsB_train.pkl"
ARMS = dict(G="real", Gshuf="donor", Goff="off")
IM_MF = ["tools.plan_meanflow_register"]
IM_GGS = ["tools.ggs_teacher_register", "tools.ggs_decoder_register", "tools.ggs_nusc_register"]
fail = []


def check(n, c, d=""):
    print(("PASS " if c else "FAIL ") + n + (f"  ({d})" if d else ""), flush=True)
    c or fail.append(n)


def d_(c):
    return copy.deepcopy(c._cfg_dict.to_dict())


def none_vs_base(a, b, name, train):
    """a = none 군, b = 기준. 허용 경로를 맞춰 지운 뒤 나머지 비교."""
    ok = a["custom_imports"]["imports"] == b["custom_imports"]["imports"] + IM_MF
    check(f"{name} custom_imports = 기준 + MeanFlow 등록", ok)
    a["custom_imports"] = b["custom_imports"]
    od = a["model"]["head"]["onedecoder_head"]
    pm = od.pop("plan_meanflow")
    check(f"{name} 디코더 SparseOneDecoderMeanFlow·머리 PlanMeanFlowHead(ego_fut_ts 6, n_draws 4, 1 스텝, splat 사전)",
          od["type"] == "SparseOneDecoderMeanFlow" and pm["type"] == "PlanMeanFlowHead" and pm["ego_fut_ts"] == 6 and pm["n_draws"] == 4
          and pm["infer_steps"] == 1 and pm.get("prior_mode", "splat") == "splat")
    od["type"] = b["model"]["head"]["onedecoder_head"]["type"]
    for sp in ("val", "test"):
        if sp in a["data"]:
            check(f"{name} data.{sp}.ann_file = 겹 B(val 금지)", a["data"][sp]["ann_file"] == ANN_B)
            a["data"][sp]["ann_file"] = b["data"][sp]["ann_file"]
    check(f"{name} data.train.ann_file = 겹 A", a["data"]["train"]["ann_file"] == ANN_A)
    a["data"]["train"]["ann_file"] = b["data"]["train"]["ann_file"]
    if train:
        check(f"{name} SFT 정답 = 겹 A 부분집합(원본 행 그대로)", a["data"]["train"]["plan_sft_target_file"] == "results/ggs_nusc_20261201/targets_mcmc_ggsA.npz")
        a["data"]["train"]["plan_sft_target_file"] = b["data"]["train"]["plan_sft_target_file"]
    for k in ("run_name",):
        a.pop(k, None); b.pop(k, None)
    if train:
        ck = a["optimizer"]["paramwise_cfg"]["custom_keys"]
        check(f"{name} lr 배수 plan_meanflow ×100 추가, 나머지 기준과 같음", ck.pop("plan_meanflow") == dict(lr_mult=100.0))
        for k in ("load_from", "init_ckpt", "runner", "checkpoint_config", "evaluation", "custom_hooks"):
            a.pop(k, None); b.pop(k, None)
    else:
        a["evaluation"].pop("jsonfile_prefix", None); b.get("evaluation", {}).pop("jsonfile_prefix", None)
    d = diff(a, b)
    check(f"{name} 나머지 전부 기준과 동일", not d, f"다른 경로 {d[:8]}")


def ggs_vs_none(a, b, arm, name):
    src = ARMS[arm]
    check(f"{name} custom_imports = none + GGS 등록 3 개", a["custom_imports"]["imports"] == b["custom_imports"]["imports"] + IM_GGS)
    a["custom_imports"] = b["custom_imports"]
    od_a, od_b = a["model"]["head"]["onedecoder_head"], b["model"]["head"]["onedecoder_head"]
    check(f"{name} 디코더 형 GGSNusc", od_a["type"] == "SparseOneDecoderMeanFlowGGSNusc" and od_b["type"] == "SparseOneDecoderMeanFlow")
    od_a["type"] = od_b["type"]
    pa, pb = od_a["plan_meanflow"], od_b["plan_meanflow"]
    extra = set(pa) - set(pb)
    same = all(pa[k] == pb[k] for k in pb if k != "type")
    cal = pa.get("calib", {})
    check(f"{name} plan_meanflow: 기존 인자 동일·추가 = GGS 인자뿐·출처 {src}·λ_rec 0.1·C 64·ego_fwd 0·calib nuScenes(lidar_height)",
          pa["type"] == "PlanMeanFlowHeadGGSNusc" and same and extra == GGS_KEYS and pa["teacher_source"] == src and pa["rec_weight"] == 0.1
          and pa["feat_dims"] == 64 and pa["ego_fwd"] == 0.0 and "lidar_height" in cal
          and tuple(pa["norm_scale"]) == tuple(od_a["plan_diffusion"]["norm_scale"]), f"추가 {sorted(extra)}")
    od_a["plan_meanflow"] = pb
    for split in ("train", "val", "test"):
        if split not in a.get("data", {}) or "pipeline" not in a["data"][split]:
            continue
        pl, loaders, added = strip_pipeline(a["data"][split]["pipeline"])
        geo = [x for x in loaders if x["type"] == "LoadTeacherGeomNavsim"]
        don = [x for x in loaders if x["type"] == "LoadTeacherDonorSlotsNavsim"]
        ok = len(geo) == 1 and geo[0]["source"] == ("donor" if src == "donor" else "real") and len(don) == (1 if src == "donor" else 0)
        ok = ok and geo[0]["geom_file"] == "results/ggs_nusc_20261201/teacher_geom_nusc_train.npz"
        if src == "donor":
            ok = ok and geo[0]["donor_map"] == don[0]["map_file"] == "results/ggs_nusc_20261201/donor_map_nusc_train.json" \
                and don[0]["folders"] == ["detection", "map"] and don[0]["cache_root"] == "data/nuscenes/laq_cache"
        need_k = ["teacher_geom_obj", "teacher_geom_map"] + (["qwen_hidden_ggs", "qwen_mask_ggs", "qwen_type_ggs"] if src == "donor" else [])
        need_m = ["teacher_geom_src"] + (["teacher_slots_src"] if src == "donor" else [])
        ok = ok and added.get("keys") == need_k and added.get("meta_keys") == need_m
        check(f"{name} data.{split} 파이프라인: GGS 로더({src})·Collect 추가분만", ok, f"로더 {[x['type'] for x in loaders]}")
        a["data"][split]["pipeline"] = pl
    a.pop("run_name", None); b.pop("run_name", None)
    if "evaluation" in a and "evaluation" in b:
        a["evaluation"].pop("jsonfile_prefix", None); b["evaluation"].pop("jsonfile_prefix", None)
    d = diff(a, b)
    check(f"{name} 나머지 전부 none 군과 동일(시작 가중치·동결·EMA·lr·길이·자료)", not d, f"다른 경로 {d[:8]}")


def main():
    # (0) 기준 = 실제 실행 config
    for s in (0, 1, 2):
        a, b = d_(Config.fromfile(TRAIN_SRC)), d_(Config.fromfile(RUN_CFG.format(s=s)))
        d = [x for x in diff(a, b) if x not in ("gpu_ids", "work_dir")]   # 실행 때 train.py 가 넣는 값
        check(f"기준 sft_mcmc.py = 이전 언어 최종 s{s} 실행 사본(실행 시 추가 gpu_ids·work_dir 밖 다른 경로 없음)", not d, f"{d[:8]}")
    fz = Config.fromfile(FROZEN_SRC)
    fz_hook = [h for h in fz.custom_hooks if h["type"] == "FreezeParamsHook"][0]
    cfgs = {}
    for s in (0, 1, 2):
        cn = Config.fromfile(f"{D}/ft_none_s{s}.py")
        cfgs[("none", s)] = cn
        init = f"./results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s{s}/iter_7032_ema.pth"
        fh = [h for h in cn.custom_hooks if h["type"] == "FreezeParamsHook"]
        eh = [h for h in cn.custom_hooks if h["type"] == "EMASidecarHook"]
        ref = dict(fz_hook); ref["ref_checkpoint"] = init
        check(f"ft_none_s{s} 시작·동결 ref = 최종 s{s} EMA(존재), 동결 hook = 인지 고정 hook(ref 만 다름), EMA 0.997959/196/6, 6,456 iter, 누적 6, lr 2e-6",
              cn.load_from == init and os.path.exists(init) and len(fh) == 1 and dict(fh[0]) == ref and len(eh) == 1
              and eh[0]["decay"] == 0.997959 and eh[0]["ramp_steps"] == 196 and eh[0]["update_every"] == 6
              and cn.runner.max_iters == 6456 and cn.optimizer_config.cumulative_iters == 6 and cn.optimizer.lr == 2e-6
              and cn.checkpoint_config.interval == 6456)
        none_vs_base(d_(cn), d_(Config.fromfile(TRAIN_SRC)), f"ft_none_s{s}", True)
        for arm in ARMS:
            cg = Config.fromfile(f"{D}/ft_{arm}_s{s}.py")
            cfgs[(arm, s)] = cg
            ggs_vs_none(d_(cg), d_(cn), arm, f"ft_{arm}_s{s}")
    tn = Config.fromfile(f"{D}/test_none.py")
    cfgs[("none", "test")] = tn
    none_vs_base(d_(tn), d_(Config.fromfile(TEST_SRC)), "test_none", False)
    for arm in ARMS:
        ct = Config.fromfile(f"{D}/test_{arm}.py")
        cfgs[(arm, "test")] = ct
        ggs_vs_none(d_(ct), d_(tn), arm, f"test_{arm}")
    for f in ("results/ggs_nusc_20261201/teacher_geom_nusc_train.npz", "results/ggs_nusc_20261201/donor_map_nusc_train.json", ANN_A, ANN_B,
              "results/ggs_nusc_20261201/calib_teacher_geom_nusc.json"):
        check(f"자료 파일 존재 {f}", os.path.exists(f))
    # ---------------- (5) 모델 빌드
    from mmcv.runner import load_checkpoint
    from mmcv.utils import import_modules_from_strings
    from mmdet.models import build_detector
    c0 = cfgs[("G", 0)]
    import_modules_from_strings(**c0.custom_imports)
    importlib.import_module(os.path.dirname(c0.plugin_dir).replace("/", "."))
    from projects.mmdet3d_plugin.apis.freeze_params_hook import build_trainable_regex
    sets = {}
    base_cfg = Config.fromfile(TRAIN_SRC)
    for arm, cfg in [("base", base_cfg), ("none", cfgs[("none", 0)])] + [(a_, cfgs[(a_, 0)]) for a_ in ARMS]:
        torch.manual_seed(0)
        m = build_detector(cfg.model)
        rx = build_trainable_regex(fz_hook["trainable_regex"], list(m.head.onedecoder_head.operation_order), fz_hook["trainable_ops"])
        names = [n for n, _ in m.named_parameters()]
        sets[arm] = (set(names), {n for n in names if rx.search(n)}, set(m.state_dict()))
        print(f"     [{arm}] 매개변수 텐서 {len(names)}, 학습 {len(sets[arm][1])}", flush=True)
        if arm in ("base", "none", "G"):
            import functools
            tl = torch.load
            torch.load = functools.partial(tl, weights_only=False)
            try:
                ck = torch.load((cfg.load_from or cfgs[("none", 0)].load_from), map_location="cpu")
            finally:
                torch.load = tl
            sd = ck.get("state_dict", ck)
            miss = set(m.state_dict()) - set(sd); unexp = set(sd) - set(m.state_dict())
            if arm == "base":
                base_mu = (miss, unexp)
                print(f"     [base] 최종 s0 EMA 적재: 빠짐 {len(miss)}, 남음 {len(unexp)} {sorted(unexp)[:4]} (배포 평가와 같은 상태 — 비저장 버퍼)", flush=True)
            else:
                check(f"{arm}: 시작 가중치(최종 s0 EMA) 적재 — 빠진 키 = 기준 + plan_meanflow.* 뿐, 남는 키 = 기준과 같음(비저장 버퍼)",
                      all(k.startswith("head.onedecoder_head.plan_meanflow.") for k in miss - base_mu[0]) and bool(miss - base_mu[0])
                      and unexp == base_mu[1], f"빠짐 {len(miss - base_mu[0])}, 남음 {len(unexp)}")
        del m
    nb, tb, _ = sets["base"]
    nn_, tn_, _ = sets["none"]
    ex = nn_ - nb
    check("none 추가 매개변수 = plan_meanflow.* 뿐·모두 학습, 그 밖 학습/동결 집합 = 기준(인지 고정)",
          bool(ex) and nb <= nn_ and all(n.startswith("head.onedecoder_head.plan_meanflow.") for n in ex) and ex <= tn_
          and (tn_ - ex) == tb, f"추가 {len(ex)}")
    for arm in ARMS:
        ng, tg, kg = sets[arm]
        extra = ng - nn_
        check(f"{arm} 추가 매개변수 = plan_meanflow.ggs_* 뿐·모두 학습 대상", bool(extra) and nn_ <= ng
              and all(n.startswith("head.onedecoder_head.plan_meanflow.ggs_") for n in extra) and extra <= tg, f"추가 {len(extra)}")
        check(f"{arm} 학습/동결 집합(GGS 제외) = none 군", (tg - extra) == tn_ and (ng - tg) == (nn_ - tn_))
        qp = [n for n in ng if "qwen_token_attn" in n and "gate_sep" not in n]
        check(f"{arm} 교사 사영(qwen_token_attn, gate_sep 제외) 동결", bool(qp) and not (set(qp) & tg), f"{len(qp)} 텐서")
    check("세 GGS 군 매개변수·학습 집합 동일(교사 출처만 다름)", sets["G"][:2] == sets["Gshuf"][:2] == sets["Goff"][:2])
    for arm in ["none"] + list(ARMS):
        torch.manual_seed(0)
        mt = build_detector(cfgs[(arm, "test")].model)
        check(f"test_{arm} 빌드 state_dict 키 = ft_{arm}_s0", set(mt.state_dict()) == sets[arm][2])
        del mt
    print("결과:", "모두 통과" if not fail else f"실패 {len(fail)} 개: {fail}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
