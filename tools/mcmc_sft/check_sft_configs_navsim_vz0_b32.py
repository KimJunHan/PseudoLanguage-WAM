# 수정(2026-11-12): 새 파일(기존 파일 무수정) — tools/mcmc_sft/check_sft_configs_navsim.py 의 configs 모드를 vz0_b32 2단계 기반 SFT config
#   (configs/navsim/v2_teacher/stage2/mcmc_sft_vz0_b32/) 용으로 옮긴 것. 단언은 원본과 같고(기준 = ../train_e3_nuim_gtfilt_vz0_b32.py,
#   load_from = 그 2단계 EMA, 정답 폴더 s2e3nuim_gtfilt_vz0_b32_ema_v1) 두 가지를 더한다:
#   (a) 모든 SFT config 의 det_refine_layer.vz_mode == "zero", det_anchor_encoder.vel_dims == 2(2단계 vz0 모델 구조).
#   (b) 옛 SFT config(configs/.../mcmc_sft/sft_*.py)와 병합 차이가 정해진 키뿐(load_from·run_name·jsonfile_prefix·정답 파일 경로·vz0 두 키)
#       — "기반 모델만 바뀌고 SFT 하이퍼파라미터는 같다"를 기계적으로 확인.
#   samples/compare 모드는 원본(check_sft_configs_navsim.py)을 그대로 쓴다.
# 사용(저장소 루트, hipad env): PYTHONPATH=. python tools/mcmc_sft/check_sft_configs_navsim_vz0_b32.py configs
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_sft_configs as NU  # noqa: E402  (flat 재사용)

C = "configs/navsim/v2_teacher/stage2/"
BASE = C + "train_e3_nuim_gtfilt_vz0_b32.py"
SFT = {k: C + f"mcmc_sft_vz0_b32/sft_{k}.py" for k in ("base", "mcmc", "randc", "target_base")}
OLD_SFT = {k: C + f"mcmc_sft/sft_{k}.py" for k in SFT}
TARGET_DIR = "results/mcmc_sft_navsim/s2e3nuim_gtfilt_vz0_b32_ema_v1"
LOAD_FROM = "./results/hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32/iter_129060_ema.pth"
ALLOWED_VS_OLD = {"load_from", "run_name", "evaluation.jsonfile_prefix", "data.train.plan_sft_target_file",
                  "model.head.onedecoder_head.det_refine_layer.vz_mode",
                  "model.head.onedecoder_head.det_anchor_encoder.vel_dims"}


def cmd_configs():
    from mmcv import Config
    base = NU.flat(Config.fromfile(BASE)._cfg_dict.to_dict())
    cfgs = {k: Config.fromfile(v) for k, v in SFT.items()}
    for k, c in cfgs.items():
        f = NU.flat(c._cfg_dict.to_dict())
        diff = sorted(x for x in set(base) | set(f) if base.get(x) != f.get(x))
        print(f"== {k} vs train_e3_nuim_gtfilt_vz0_b32: {len(diff)} 항목")
        for x in diff:
            print(f"   {x}: {base.get(x)} -> {f.get(x)}")
    b = cfgs["base"]
    pb = Config.fromfile(BASE).data.train.pipeline
    assert b.data.train.pipeline == pb, "base 파이프라인이 2단계와 다르다"
    assert "plan_sft_target_file" not in b.data.train and "plan_sft_key" not in b.model.head.onedecoder_head
    for k in ("mcmc", "randc", "target_base"):
        c = cfgs[k]
        pk = c.data.train.pipeline
        assert len(pk) == len(pb)
        for x, y in zip(pb, pk):
            if x["type"] == "Collect":
                assert list(y["keys"]) == list(x["keys"]) + ["gt_ego_plan_sft_2hz"], y["keys"]
                assert y["meta_keys"] == x["meta_keys"]
            else:
                assert x == y, (x, y)
        assert c.model.head.onedecoder_head.plan_sft_key == "gt_ego_plan_sft_2hz"
        want = None if k == "target_base" else f"{TARGET_DIR}/targets_{k}.npz"
        assert c.data.train.plan_sft_target_file == want, (k, c.data.train.plan_sft_target_file)
        for split in ("val", "test"):
            assert "plan_sft_target_file" not in c.data[split]
    for k, c in cfgs.items():
        assert c.runner.max_iters == 25812 and c.optimizer.lr == 2e-6 and c.lr_config == dict(policy="Fixed"), k
        h = c.custom_hooks[0]
        assert (h["type"], h["decay"], h["ramp_steps"], h["update_every"]) == ("EMASidecarHook", 0.997959, 196, 6), k
        assert c.load_from == LOAD_FROM, (k, c.load_from)
        assert c.optimizer_config.cumulative_iters == 6 and c.data.samples_per_gpu == 8, k
        assert c.data.train.sequences_split_num == 1, k
        oh = c.model.head.onedecoder_head
        assert oh.det_refine_layer.vz_mode == "zero" and oh.det_anchor_encoder.vel_dims == 2, k   # (a)
        old = NU.flat(Config.fromfile(OLD_SFT[k])._cfg_dict.to_dict())                           # (b)
        new = NU.flat(c._cfg_dict.to_dict())
        dv = {x for x in set(old) | set(new) if old.get(x) != new.get(x)}
        assert dv <= ALLOWED_VS_OLD, (k, sorted(dv - ALLOWED_VS_OLD))
        print(f"== {k} vs 옛 SFT config: {sorted(dv)}")
    print("[OK] vz0_b32 SFT config: base = SFT 옵션 없음·2단계 파이프라인, 정답 파일 군 = base + Collect 키 1 개, "
          "일정·EMA·load_from·vz0 구조 단언 통과, 옛 SFT 와 차이는 허용 키뿐")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "configs":
        sys.exit("사용: check_sft_configs_navsim_vz0_b32.py configs (samples/compare 는 check_sft_configs_navsim.py)")
    cmd_configs()
