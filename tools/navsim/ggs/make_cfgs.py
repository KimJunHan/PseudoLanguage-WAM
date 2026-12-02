# 신규(2026-12-01): GGS-G1 관문 config 생성기(docs/ggs_planner_design_20261201.md §4.1·§6). T2 의 tools/navsim/meanflow_t2/make_cfgs.py 와
#   같은 방식: 기준 mf 군 config(configs/navsim/v2_teacher/meanflow_20261130/ft_mf_s{s}.py·test_mf.py — 끝난 관문, 읽기만)를 mmcv 로 읽어
#   GGS 관련 부분만 고친 뒤 펼친 .py 로 쓴다(파이프라인 목록에 로더를 끼워야 해서 상속 대신 펼침).
#   바뀌는 것(전부 GGS 관련): custom_imports(+GGS 등록 2 개), 디코더 형 SparseOneDecoderMeanFlowGGS, plan_meanflow 형 PlanMeanFlowHeadGGS
#   + GGS 인자(교사 출처, C 64, calib = results/ggs_20261201/calib_teacher_geom.json, λ_rec 0.1), 파이프라인(교사 기하 로더 + 섞기 군의
#   공여 슬롯 로더), Collect keys/meta_keys, run_name·평가 접두. 시작 가중치·동결·lr·배수·길이·EMA·배치는 mf 군 그대로(검사:
#   tools/verify_ggs/check_cfgs_ggs_cpu.py).
#   군: G = 실제 교사(real), Gshuf = 공여 교사 기하·슬롯(donor), Goff = 교사 Gaussian 없음(off; 로더는 real 을 읽고 머리가 무효로 둠).
#   사용: PYTHONPATH=. python tools/navsim/ggs/make_cfgs.py
import json
import os

from mmcv import Config

SRC = "configs/navsim/v2_teacher/meanflow_20261130"
DST = "configs/navsim/v2_teacher/ggs_20261201"
CALIB = json.load(open("results/ggs_20261201/calib_teacher_geom.json"))["calib"]
GEOM = "results/ggs_20261201/teacher_geom_navtrain.npz"
DONOR = "results/ggs_20261201/donor_map_navtrain.json"
ARMS = dict(G="real", Gshuf="donor", Goff="off")
IMPORTS_ADD = ["tools.ggs_teacher_register", "tools.ggs_decoder_register"]
GGS_HEAD = dict(ggs_enable=True, feat_dims=64, teacher_dims=256, img_dims=256, use_teacher_tok=True, use_img=True,
                rec_weight=0.1, rec_stride=16, ego_fwd=1.461)
HEAD = ("# 신규(2026-12-01): 생성 파일 — tools/navsim/ggs/make_cfgs.py 산출(손으로 고치지 말 것). GGS-G1 관문, 설계 docs/ggs_planner_design_20261201.md §4.1.\n"
        "#   기준 = configs/navsim/v2_teacher/meanflow_20261130 의 mf 군. GGS 관련만 다름(검사 tools/verify_ggs/check_cfgs_ggs_cpu.py).\n")
SLOT_FOLDERS = ["detection", "map"]


def _prepend(p):
    body = open(p).read()
    with open(p, "w") as f:
        f.write(HEAD + body)


def _patch_pipeline(pl, arm):
    i = [k for k, p in enumerate(pl) if p["type"] == "LoadTeacherCacheNusc"]
    assert len(i) == 1, i
    src = ARMS[arm]
    ins = [dict(type="LoadTeacherGeomNavsim", geom_file=GEOM, source="donor" if src == "donor" else "real",
                donor_map=DONOR if src == "donor" else None)]
    if src == "donor":
        base = dict(pl[i[0]])
        me = {f: v for f, v in dict(base.get("meta_expect") or {}).items() if f in SLOT_FOLDERS}
        ins.append(dict(type="LoadTeacherDonorSlotsNavsim", map_file=DONOR, folders=list(SLOT_FOLDERS), cache_root=base["cache_root"],
                        hidden_dim=base["hidden_dim"], expect_lens=None, meta_expect=me))
    for j, d in enumerate(ins):
        pl.insert(i[0] + 1 + j, d)
    col = [p for p in pl if p["type"] == "Collect"]
    assert len(col) == 1
    keys = ["teacher_geom_obj", "teacher_geom_map"] + (["qwen_hidden_ggs", "qwen_mask_ggs", "qwen_type_ggs"] if src == "donor" else [])
    mkeys = ["teacher_geom_src"] + (["teacher_slots_src"] if src == "donor" else [])
    col[0]["keys"] = list(col[0]["keys"]) + keys
    col[0]["meta_keys"] = list(col[0]["meta_keys"]) + mkeys


def patch(cfg, arm):
    ci = cfg.custom_imports
    cfg.custom_imports = dict(imports=list(ci["imports"]) + IMPORTS_ADD, allow_failed_imports=False)
    od = cfg.model.head.onedecoder_head
    assert od.type == "SparseOneDecoderMeanFlow" and od.plan_meanflow.type == "PlanMeanFlowHead", od.type
    od.type = "SparseOneDecoderMeanFlowGGS"
    pm = dict(od.plan_meanflow)
    pm.update(type="PlanMeanFlowHeadGGS", teacher_source=ARMS[arm], calib=CALIB,
              norm_scale=tuple(float(x) for x in od.plan_diffusion.norm_scale),
              norm_offset=tuple(float(x) for x in od.plan_diffusion.norm_offset), **GGS_HEAD)
    od.plan_meanflow = pm
    n = 0
    for split in ("train", "val", "test"):
        if split in cfg.data and "pipeline" in cfg.data[split] and any(p["type"] == "LoadTeacherCacheNusc" for p in cfg.data[split].pipeline):
            _patch_pipeline(cfg.data[split].pipeline, arm); n += 1
    assert n >= 1
    return cfg


def main():
    os.makedirs(DST, exist_ok=True)
    out = []
    for arm in ARMS:
        for s in (0, 1, 2):
            c = patch(Config.fromfile(f"{SRC}/ft_mf_s{s}.py"), arm)
            c.run_name = f"hipad_navsim_ggs_20261201_{arm}_s{s}"
            p = f"{DST}/ft_{arm}_s{s}.py"; c.dump(p); _prepend(p); out.append(p)
        c = patch(Config.fromfile(f"{SRC}/test_mf.py"), arm)
        c.evaluation = dict(c.get("evaluation", {}), jsonfile_prefix=f"evaluation/hipad_navsim_ggs_20261201_test_{arm}")
        p = f"{DST}/test_{arm}.py"; c.dump(p); _prepend(p); out.append(p)
    print("ok", len(out), sorted(os.path.basename(x) for x in out))


if __name__ == "__main__":
    main()
