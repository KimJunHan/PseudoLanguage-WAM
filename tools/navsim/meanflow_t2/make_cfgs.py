# 신규(2026-12-01): MeanFlow T2 관문 G1b config 생성기(문서 §10). 기존 MeanFlow 관문 config(configs/navsim/v2_teacher/meanflow_20261130/
#   ft_mf_s{s}.py·test_mf.py — 실행 중이 아닌 끝난 관문, 읽기만)를 mmcv 로 읽어 바뀌는 곳만 고친 뒤 펼친 .py 로 쓴다(상속 대신 펼침:
#   S 군은 파이프라인 목록에 공여 로더를 끼워야 하는데 mmcv 상속은 목록을 통째로 바꾸므로).
#   군: G = T2(실제 교사) + 운동학, S = T2(공여 교사, 섞기) + 운동학, O = 운동학만(T2 끔). 시드 0·1·2. 학습 길이·lr·동결·EMA 는 G1 과 같다.
import json
import os

from mmcv import Config

SRC = "configs/navsim/v2_teacher/meanflow_20261130"
DST = "configs/navsim/v2_teacher/meanflow_t2_20261201"
KIN = json.load(open("results/teacher_splat_mf_20261201/kin_calib.json"))["thr"]
DONOR = "results/teacher_splat_mf_20261201/t2_donor_map.json"
ARMS = dict(G=dict(teacher_attn=True, teacher_source="real"), S=dict(teacher_attn=True, teacher_source="donor"),
            O=dict(teacher_attn=False, teacher_source="real"))
IMPORTS = ["tools.navsim_v2_teacher_register", "tools.plan_diffusion_map_register", "tools.plan_meanflow_register",
           "tools.plan_meanflow_t2_register"]
HEAD = "# 수정(2026-12-01): 생성 파일 — tools/navsim/meanflow_t2/make_cfgs.py 산출(손으로 고치지 말 것). 설계 docs/teacher_linked_splat_meanflow_20261201.md §10.\n"


def _prepend(p):
    body = open(p).read()
    with open(p, "w") as f:
        f.write(HEAD + body)


def patch(cfg, arm, train):
    cfg.custom_imports = dict(imports=IMPORTS, allow_failed_imports=False)
    od = cfg.model.head.onedecoder_head
    assert od.type == "SparseOneDecoderMeanFlow" and od.plan_meanflow.type == "PlanMeanFlowHead", od.type
    od.type = "SparseOneDecoderMeanFlowT2"
    pm = dict(od.plan_meanflow)
    pm.update(type="PlanMeanFlowHeadT2", kin_weight=1.0, kin_thr={k: float(v) for k, v in KIN.items()}, kin_dt=0.5,
              teacher_dims=256, n_heads=8, **ARMS[arm])
    od.plan_meanflow = pm
    if arm == "S":
        for split in (["train"] if train else []) + ["test"]:
            pl = cfg.data[split].pipeline
            i = [k for k, p in enumerate(pl) if p["type"] == "LoadTeacherCacheNusc"]
            assert len(i) == 1, (split, i)
            src = dict(pl[i[0]]); src["type"] = "LoadTeacherDonorNavsim"; src["map_file"] = DONOR
            pl.insert(i[0] + 1, src)
            col = [p for p in pl if p["type"] == "Collect"]
            assert len(col) == 1
            col[0]["keys"] = list(col[0]["keys"]) + ["qwen_hidden_mf", "qwen_mask_mf", "qwen_type_mf"]
    return cfg


def main():
    os.makedirs(DST, exist_ok=True)
    for arm in ARMS:
        for s in (0, 1, 2):
            c = patch(Config.fromfile(f"{SRC}/ft_mf_s{s}.py"), arm, True)
            c.run_name = f"hipad_navsim_meanflow_t2_20261201_{arm}_s{s}"
            p = f"{DST}/ft_{arm}_s{s}.py"; c.dump(p); _prepend(p)
        c = patch(Config.fromfile(f"{SRC}/test_mf.py"), arm, False)
        c.evaluation = dict(c.get("evaluation", {}), jsonfile_prefix=f"evaluation/hipad_navsim_meanflow_t2_20261201_test_{arm}")
        p = f"{DST}/test_{arm}.py"; c.dump(p); _prepend(p)
    print("ok", sorted(os.listdir(DST)))


if __name__ == "__main__":
    main()
