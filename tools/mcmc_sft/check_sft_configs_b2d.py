# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전) — 새 파일. configs/b2d/v2_teacher/stage2/mcmc_sft/*.py 정적 검사(CPU, 모델 빌드 없음).
"""단언:
  sft_base  : ../train_e3_nuim.py(2단계) 와 다른 값은 허용 목록뿐(load_from·일정·lr·EMA·저장·평가 접두·worker·run_name·SFT 변수).
              load_from = 2단계 EMA 변환본, max_iters 35,212 = 8,803 step × 4, lr 2e-5 고정, EMA 규칙(창 11.39 %, ramp 4.556 %).
  sft_target_base : sft_base 와 다른 값은 custom_imports(+등록 모듈)·train 데이터셋 type·plan_sft_target_file·train Collect 끝 키 하나·
              디코더 type·plan_sft_key_multi 뿐. train 파이프라인은 2단계와 Collect keys 끝 "gt_ego_plan_sft_2hz" 하나만 다르다.
  sft_mcmc / sft_randc : sft_target_base 와 다른 값은 정답 파일·평가 접두·run_name 뿐, 정답 파일 이름 = targets_<군>.npz.
  모든 config: val/test 데이터셋·파이프라인은 2단계와 같다(SFT 키 없음).
사용: PYTHONPATH=. python tools/mcmc_sft/check_sft_configs_b2d.py configs   (종료 코드 0 = 통과)
"""
import sys

from mmcv import Config

S2 = "configs/b2d/v2_teacher/stage2/train_e3_nuim.py"
D = "configs/b2d/v2_teacher/stage2/mcmc_sft"
TARGET_DIR = "results/mcmc_sft_b2d/s2e3nuim_ema_v1"
BASE_CK = "results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth"
SFT_KEY = "gt_ego_plan_sft_2hz"


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}{k}."))
    else:
        out[p[:-1]] = d
    return out


def diff(a, b):
    fa, fb = flat(a), flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, "<없음>") != fb.get(k, "<없음>"))


def allowed(keys, prefixes):
    bad = [k for k in keys if not any(k == p or k.startswith(p + ".") for p in prefixes)]
    assert not bad, f"허용 밖 차이: {bad}"


def main(root="configs"):
    assert root == "configs", root
    load = lambda p: Config.fromfile(p, import_custom_modules=False)._cfg_dict.to_dict()  # noqa: E731
    s2 = load(S2)
    base = load(f"{D}/sft_base.py")
    tb = load(f"{D}/sft_target_base.py")
    arms = {a: load(f"{D}/sft_{a}.py") for a in ("mcmc", "randc")}

    # ---- sft_base vs 2단계
    allowed(diff(s2, base), ["load_from", "runner", "lr_config", "optimizer.lr", "checkpoint_config", "custom_hooks",
                             "evaluation", "data.workers_per_gpu", "run_name", "sft_steps", "max_iters", "sft_lr"])
    assert base["load_from"].lstrip("./") == BASE_CK.lstrip("./") and base["load_from"] == "./" + BASE_CK, base["load_from"]
    acc = base["optimizer_config"]["cumulative_iters"]
    assert acc == 4 and base["cumulative_iters"] == 4
    s2_steps = s2["runner"]["max_iters"] // acc
    assert s2_steps == 44016, s2_steps
    steps = base["runner"]["max_iters"] // acc
    assert steps * acc == base["runner"]["max_iters"] == 35212 and steps == int(0.2 * s2_steps), steps
    assert base["optimizer"]["lr"] == 2e-5 == s2["optimizer"]["lr"] / 10, (base["optimizer"]["lr"], s2["optimizer"]["lr"])
    assert base["lr_config"] == {"policy": "Fixed"}, base["lr_config"]
    h = [x for x in base["custom_hooks"] if x["type"] == "EMASidecarHook"]
    assert len(h) == 1 and h[0]["update_every"] == acc
    win = round(0.11390 * steps); ramp = round(0.04556 * steps)
    assert abs(h[0]["decay"] - round(1 - 1 / win, 6)) < 1e-9 and h[0]["ramp_steps"] == ramp, (h[0], win, ramp)
    assert base["checkpoint_config"]["interval"] % acc == 0
    assert base["data"]["workers_per_gpu"] == 12
    for sp in ("val", "test"):
        assert base["data"][sp] == s2["data"][sp], sp

    # ---- sft_target_base vs sft_base
    d = diff(base, tb)
    allowed(d, ["custom_imports", "data.train.type", "data.train.plan_sft_target_file", "data.train.pipeline",
                "model.head.onedecoder_head.type", "model.head.onedecoder_head.plan_sft_key_multi",
                "det_class_names", "map_roi_size", "map_num_pts", "strides", "num_depth_layers", "img_norm_cfg",
                "teacher_folders", "teacher_loader", "train_pipeline"])
    for k in ("det_class_names", "map_roi_size", "map_num_pts", "strides", "num_depth_layers", "img_norm_cfg", "teacher_folders",
              "teacher_loader"):
        if k in s2:
            assert tb[k] == s2[k], k
    assert tb["custom_imports"]["imports"] == s2["custom_imports"]["imports"] + ["tools.b2d_mcmc_sft_register"]
    assert tb["data"]["train"]["type"] == "Bench2DriveSFTDataset" and s2["data"]["train"]["type"] == "Bench2DriveDataset"
    assert tb["data"]["train"]["plan_sft_target_file"] is None
    assert tb["model"]["head"]["onedecoder_head"]["type"] == "SparseOneDecoderB2DSFT"
    assert s2["model"]["head"]["onedecoder_head"].get("type", "SparseOneDecoder") == "SparseOneDecoder"
    assert tb["model"]["head"]["onedecoder_head"]["plan_sft_key_multi"] == SFT_KEY
    assert s2["model"]["head"]["onedecoder_head"].get("plan_sft_key") is None
    p2, pt = s2["data"]["train"]["pipeline"], tb["data"]["train"]["pipeline"]
    assert len(p2) == len(pt) and p2[:-1] == pt[:-1], "train 파이프라인(Collect 앞)이 2단계와 다르다"
    c2, ct = p2[-1], pt[-1]
    assert ct["keys"] == c2["keys"] + [SFT_KEY] and ct["meta_keys"] == c2["meta_keys"] and ct["type"] == c2["type"] == "Collect"
    for sp in ("val", "test"):
        assert tb["data"][sp] == s2["data"][sp] and SFT_KEY not in str(tb["data"][sp]), sp

    # ---- 군
    for a, c in arms.items():
        allowed(diff(tb, c), ["data.train.plan_sft_target_file", "evaluation.jsonfile_prefix", "run_name"])
        assert c["data"]["train"]["plan_sft_target_file"] == f"{TARGET_DIR}/targets_{a}.npz", c["data"]["train"]["plan_sft_target_file"]
        assert c["run_name"] == f"hipad_b2d_laq_v2_teacher_stage3_sft_{a}"
    assert base["run_name"] == "hipad_b2d_laq_v2_teacher_stage3_sft_base"
    print(f"B2D SFT config 검사 통과: step {steps}(2단계 {s2_steps} 의 20 %), max_iters {steps * acc}, lr {base['optimizer']['lr']}, "
          f"EMA {h[0]['decay']}/{h[0]['ramp_steps']}, 군 {sorted(arms)} + base")


if __name__ == "__main__":
    main(*sys.argv[1:])
