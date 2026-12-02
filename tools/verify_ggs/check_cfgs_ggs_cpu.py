# 신규(2026-12-01): GGS-G1 관문 config CPU 검사(docs/ggs_planner_design_20261201.md §4.1·§6). GPU 안 씀.
#   (1) 12 개 config(학습 9 + 평가 3) Config.fromfile 적재.
#   (2) 기계적 비교: 각 GGS config 를 같은 시드의 mf 군 config(meanflow_20261130/ft_mf_s{s}.py, test_mf.py)와 재귀 비교해 달라진 경로가
#       허용 목록(GGS 관련)뿐인지 확인 — 시작 가중치·동결 hook·EMA·lr·배수·길이·배치·데이터·사전 등 나머지는 모두 같아야 한다.
#       허용: custom_imports(+GGS 등록 2 개만 추가), 디코더 형, plan_meanflow(형 + GGS 인자만 추가, 기존 인자 값 동일), 각 split 파이프라인에
#       끼운 GGS 로더·Collect keys/meta_keys 추가분, run_name, 평가 jsonfile_prefix. 교사 출처·로더 출처가 군과 맞는지도 확인.
#   (3) 모델 빌드(CPU, 시드 0 config): 추가 매개변수 = plan_meanflow.ggs_* 뿐이고 모두 학습 대상, 그 밖의 학습/동결 집합 = mf 군과 같음,
#       교사 사영(qwen_token_attn.qwen_token_proj·token_type_embed) 동결. 평가 config 빌드 키 = 학습 config 빌드 키.
#   사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_ggs/check_cfgs_ggs_cpu.py
import copy
import importlib
import os
import sys

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
from mmcv import Config  # noqa: E402

torch.set_num_threads(min(8, os.cpu_count() or 1))
MF = "configs/navsim/v2_teacher/meanflow_20261130"
D = "configs/navsim/v2_teacher/ggs_20261201"
ARMS = dict(G="real", Gshuf="donor", Goff="off")
GGS_KEYS = {"ggs_enable", "teacher_source", "feat_dims", "teacher_dims", "img_dims", "use_teacher_tok", "use_img", "calib",
            "rec_weight", "rec_stride", "norm_scale", "norm_offset", "ego_fwd"}
GGS_LOADERS = {"LoadTeacherGeomNavsim", "LoadTeacherDonorSlotsNavsim"}
fail = []


def check(n, c, d=""):
    print(("PASS " if c else "FAIL ") + n + (f"  ({d})" if d else ""), flush=True)
    c or fail.append(n)


def diff(a, b, path=""):
    """a, b 를 재귀 비교 → 다른 경로 목록."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append(p)
            else:
                out += diff(a[k], b[k], p)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(path)
    return out


def strip_pipeline(pl):
    """GGS 로더를 빼고 Collect 의 GGS 추가 키를 뺀 사본 + 뺀 것 기록."""
    pl = copy.deepcopy(pl)
    loaders = [p for p in pl if p["type"] in GGS_LOADERS]
    pl = [p for p in pl if p["type"] not in GGS_LOADERS]
    added = {}
    for p in pl:
        if p["type"] == "Collect":
            ks = [k for k in p["keys"] if k.startswith("teacher_geom") or k.endswith("_ggs")]
            mk = [k for k in p["meta_keys"] if k in ("teacher_geom_src", "teacher_slots_src")]
            p["keys"] = [k for k in p["keys"] if k not in ks]
            p["meta_keys"] = [k for k in p["meta_keys"] if k not in mk]
            added = dict(keys=ks, meta_keys=mk)
    return pl, loaders, added


def compare(cg, cm, arm, name):
    a, b = copy.deepcopy(cg._cfg_dict.to_dict()), copy.deepcopy(cm._cfg_dict.to_dict())
    src = ARMS[arm]
    # custom_imports
    ia, ib = a["custom_imports"]["imports"], b["custom_imports"]["imports"]
    check(f"{name} custom_imports = mf + GGS 등록 2 개", ia == ib + ["tools.ggs_teacher_register", "tools.ggs_decoder_register"])
    a["custom_imports"] = b["custom_imports"]
    od_a, od_b = a["model"]["head"]["onedecoder_head"], b["model"]["head"]["onedecoder_head"]
    check(f"{name} 디코더 형", od_a["type"] == "SparseOneDecoderMeanFlowGGS" and od_b["type"] == "SparseOneDecoderMeanFlow")
    od_a["type"] = od_b["type"]
    pa, pb = od_a["plan_meanflow"], od_b["plan_meanflow"]
    extra = set(pa) - set(pb)
    same = all(pa[k] == pb[k] for k in pb if k != "type")
    check(f"{name} plan_meanflow: 기존 인자 값 동일·추가 = GGS 인자뿐·교사 출처 {src}·λ_rec 0.1·C 64",
          pa["type"] == "PlanMeanFlowHeadGGS" and same and extra == GGS_KEYS and pa["teacher_source"] == src
          and pa["rec_weight"] == 0.1 and pa["feat_dims"] == 64 and pa["ggs_enable"] is True, f"추가 {sorted(extra)}")
    od_a["plan_meanflow"] = pb
    for split in ("train", "val", "test"):
        if split not in a.get("data", {}) or "pipeline" not in a["data"][split]:
            continue
        pl, loaders, added = strip_pipeline(a["data"][split]["pipeline"])
        geo = [x for x in loaders if x["type"] == "LoadTeacherGeomNavsim"]
        don = [x for x in loaders if x["type"] == "LoadTeacherDonorSlotsNavsim"]
        ok = len(geo) == 1 and geo[0]["source"] == ("donor" if src == "donor" else "real") and len(don) == (1 if src == "donor" else 0)
        if src == "donor":
            ok = ok and geo[0]["donor_map"] == don[0]["map_file"] and don[0]["folders"] == ["detection", "map"]
        need_k = ["teacher_geom_obj", "teacher_geom_map"] + (["qwen_hidden_ggs", "qwen_mask_ggs", "qwen_type_ggs"] if src == "donor" else [])
        need_m = ["teacher_geom_src"] + (["teacher_slots_src"] if src == "donor" else [])
        ok = ok and added.get("keys") == need_k and added.get("meta_keys") == need_m
        check(f"{name} data.{split} 파이프라인: GGS 로더({src})·Collect 추가분만", ok, f"로더 {[x['type'] for x in loaders]}")
        a["data"][split]["pipeline"] = pl
    a.pop("run_name", None); b.pop("run_name", None)
    if "evaluation" in a and "evaluation" in b:
        a["evaluation"].pop("jsonfile_prefix", None); b["evaluation"].pop("jsonfile_prefix", None)
    d = diff(a, b)
    check(f"{name} 나머지 전부 mf 군과 동일(시작 가중치·동결 hook·EMA·lr·배수·길이·배치·데이터·사전)", not d, f"다른 경로 {d[:8]}")
    return a


def main():
    cfgs = {}
    for arm in ARMS:
        for s in (0, 1, 2):
            cg, cm = Config.fromfile(f"{D}/ft_{arm}_s{s}.py"), Config.fromfile(f"{MF}/ft_mf_s{s}.py")
            cfgs[(arm, s)] = cg
            compare(cg, cm, arm, f"ft_{arm}_s{s}")
            check(f"ft_{arm}_s{s} 길이 6456·누적 6·lr 2e-6·배수(plan_meanflow ×100, plan_refine ×10)·load_from GRPO s{s}",
                  cg.runner.max_iters == 6456 and cg.optimizer_config.cumulative_iters == 6 and cg.optimizer.lr == 2e-6
                  and cg.optimizer.paramwise_cfg.custom_keys["plan_meanflow"]["lr_mult"] == 100.0
                  and cg.optimizer.paramwise_cfg.custom_keys["plan_refine"]["lr_mult"] == 10.0
                  and cg.load_from == f"./results/grpo_navsim_safe_20261116/runs/full_s{s}/final_ema.pth" and os.path.exists(cg.load_from))
        ct, cm = Config.fromfile(f"{D}/test_{arm}.py"), Config.fromfile(f"{MF}/test_mf.py")
        cfgs[(arm, "test")] = ct
        compare(ct, cm, arm, f"test_{arm}")
    for f in ("results/ggs_20261201/teacher_geom_navtrain.npz", "results/ggs_20261201/donor_map_navtrain.json"):
        check(f"자료 파일 존재 {f}", os.path.exists(f))
    # ---------------- 모델 빌드
    from mmcv.utils import import_modules_from_strings
    from mmdet.models import build_detector
    c0 = cfgs[("G", 0)]
    import_modules_from_strings(**c0.custom_imports)
    importlib.import_module(os.path.dirname(c0.plugin_dir).replace("/", "."))
    from projects.mmdet3d_plugin.apis.freeze_params_hook import build_trainable_regex
    sets = {}
    for arm, cfg in [("mf", Config.fromfile(f"{MF}/ft_mf_s0.py"))] + [(a_, cfgs[(a_, 0)]) for a_ in ARMS]:
        torch.manual_seed(0)
        m = build_detector(cfg.model)
        fh = [h for h in cfg.custom_hooks if h["type"] == "FreezeParamsHook"][0]
        rx = build_trainable_regex(fh["trainable_regex"], list(m.head.onedecoder_head.operation_order), fh["trainable_ops"])
        names = [n for n, _ in m.named_parameters()]
        sets[arm] = (set(names), {n for n in names if rx.search(n)}, set(m.state_dict()))
        print(f"     [{arm}] 매개변수 텐서 {len(names)}, 학습 {len(sets[arm][1])}", flush=True)
        del m
    nm, tm, km = sets["mf"]
    for arm in ARMS:
        ng, tg, kg = sets[arm]
        extra = ng - nm
        check(f"{arm} 추가 매개변수 = plan_meanflow.ggs_* 뿐·모두 학습 대상", bool(extra) and nm <= ng
              and all(n.startswith("head.onedecoder_head.plan_meanflow.ggs_") for n in extra) and extra <= tg, f"추가 {len(extra)}")
        check(f"{arm} 학습/동결 집합(GGS 제외) = mf 군", (tg - extra) == tm and (ng - tg) == (nm - tm))
        qp = [n for n in ng if n.startswith("head.onedecoder_head.qwen_token_attn.qwen_token_proj") or n.endswith("qwen_token_attn.token_type_embed")]
        check(f"{arm} 교사 사영(qwen_token_proj·token_type_embed) 동결", bool(qp) and not (set(qp) & tg), f"{len(qp)} 텐서")
    check("세 군 매개변수·학습 집합 동일(교사 출처만 다름)", sets["G"][:2] == sets["Gshuf"][:2] == sets["Goff"][:2])
    for arm in ARMS:
        torch.manual_seed(0)
        mt = build_detector(cfgs[(arm, "test")].model)
        check(f"test_{arm} 빌드 state_dict 키 = ft_{arm}_s0", set(mt.state_dict()) == sets[arm][2])
        del mt
    print("결과:", "모두 통과" if not fail else f"실패 {len(fail)} 개: {fail}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
