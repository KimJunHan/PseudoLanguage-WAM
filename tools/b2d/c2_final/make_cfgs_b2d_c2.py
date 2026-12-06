# 수정(2026-12-06): B2D 통합 C2 최종 config 생성기(새 파일). 리스트(파이프라인)는 mmcv 상속 병합이 안 되므로 현행 B2D config 의 파이프라인을
#   그대로 읽어 Collect meta_keys 끝에 "teacher_key"(LoadTeacherCacheB2D 출력 = C1 교사 캐시와 같은 키프레임 키; C2 교사 기하 조회용)만 더해 적는다.
#   나머지 값은 손으로 쓴 머리 부분(HEAD)에 있다. 출력 = configs/b2d/c2_final_20261206/*.py. CPU 전용.
#   사용(cwd = 저장소 루트): CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/c2_final/make_cfgs_b2d_c2.py
import os
import pprint

from mmcv import Config

OUT = "configs/b2d/c2_final_20261206"
GEOM = "results/ggs_b2d_20261201/teacher_geom_b2d.npz"
CALIB = "results/ggs_b2d_20261201/calib_teacher_geom_b2d.json"
C2R = f'c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom="{GEOM}", calib="{CALIB}")'
C2RE = "c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03)"
C2RP = "c2rp=dict(w_mfe=1.0, lam_occ=1.0, ego_status_dim=6)"
C2RPB = ('c2rp_b2d=dict(cmd_dim=6, norm_offset=(0.0, 16.0), norm_scale=(31.0, 32.0), time_group=("temp", "2hz"),\n'
         '                  rescore_groups=[("spat", "2m"), ("temp", "2hz")])')
PDE = 'plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3)'
IMP = 'custom_imports = dict(imports=["tools.c2_b2d_register"], allow_failed_imports=False)'
HEAD2 = (f'model = dict(head=dict(onedecoder_head=dict(\n    type="SparseOneDecoderDNC2RPEB2D",\n    det_denoising=dict(enabled=False),\n'
         f'    {C2R},\n    {C2RE},\n    {C2RP},\n    {C2RPB},\n    {PDE})))\n')

HEAD2_SFT = HEAD2.replace(PDE, PDE + ',\n    plan_sft_key_multi="gt_ego_plan_sft_2hz"')

FILES = {
    "stage1_train_ddp1.py": dict(base="../v2_teacher/stage1/train_e3_nuim.py", splits=("train", "val", "test"), head=(
        "# 수정(2026-12-06): B2D 통합 C2 최종 1 단계(처음부터, GPU 1 장) — 새 파일(tools/b2d/c2_final/make_cfgs_b2d_c2.py 생성). 사전 등록 초안 docs/c2_final_b2d_prereg_20261206.md.\n"
        "#   = ../v2_teacher/stage1/train_e3_nuim.py(현재 B2D 1 단계 레시피: 1 GPU × batch 16 × 누적 4 = 64 표본/step, lr 2e-4, 176,064 iter = 44,016 step,\n"
        "#     예열 2,000 iter, EMA 0.999801/ramp 2,005, grad clip 25, fp16 정적 ×32 → StrictGradientCumulativeFp16OptimizerHook, FPN bf16, nuImages R50 초기값)\n"
        "#   + 검출 DN(nuScenes·NAVSIM C2 최종과 같은 값: SparseBox3DTargetDN 그룹 5·시간 그룹 3, DNInstanceBank; 학습 전용)\n"
        "#   + 통합 C2-R+E(같은 값: level 2·w_occ 1·w_mf 1·τ_prune 1.0·τ_split ln2·temp 0.03), 교사 장만 B2D(GGS npz·B2D 보정표, 키프레임 강체 보상).\n"
        "#   Collect meta_keys 에 teacher_key 추가(C2 교사 기하 키). gt_agent_fut_trajs·masks 는 현행 B2D 1 단계가 이미 모은다.\n"
        "#   inter_graph_model=None: 현행 B2D 1 단계만 inter_gnn(계획·자차 쿼리 ← det·map 키)을 켜 두었는데 1 단계 계획·자차 손실 가중이 0 이고\n"
        "#     gnn 에서 det·map 은 단독 그룹이라(plan·ego 가 det·map 에 닿는 경로 없음) 어떤 손실에도 기여하지 않는 계층이다. nuScenes·NAVSIM 1 단계와 같이\n"
        "#     끈다(검출 DN 은 inter_gnn 과 함께 쓰는 규칙이 없어 즉시 실패 — decoder_dn.py). 2 단계는 현행처럼 켜고 새로 초기화된다(load_from 비엄격).\n"
        f"{IMP}\n"
        "model = dict(head=dict(onedecoder_head=dict(\n"
        '    type="SparseOneDecoderDNC2REB2D",\n'
        "    det_denoising=dict(enabled=True),\n"
        "    inter_graph_model=None,\n"
        '    det_instance_bank=dict(type="DNInstanceBank"),\n'
        '    det_sampler=dict(type="SparseBox3DTargetDN", num_dn_groups=5, num_temp_dn_groups=3),\n'
        f"    {C2R},\n    {C2RE})))\n"
        'run_name = "hipad_b2d_c2final_stage1_ddp1"\n')),
    "stage2_train_ddp1.py": dict(base="../v2_teacher/stage2/train_e3_nuim.py", splits=("train", "val", "test"), head=(
        "# 수정(2026-12-06): B2D 통합 C2 최종 2 단계 — 새 파일(생성기 tools/b2d/c2_final/make_cfgs_b2d_c2.py). 사전 등록 초안 docs/c2_final_b2d_prereg_20261206.md.\n"
        "#   = ../v2_teacher/stage2/train_e3_nuim.py(현재 B2D 2 단계: 1 GPU × batch 8 × 누적 4, 176,064 iter, lr 2e-4, E2·E3, fp16 ×32 strict)\n"
        "#   + C2-RPE(질의 장면 키·MeanFlow 자차 궤적 사전·E 신뢰도 미래 점유 재채점, w_mfe 1·λ_occ 1) + C3-E(e_floor 0.3). DN 끔(1 단계 학습 전용).\n"
        "#   B2D 차이(c2rp_b2d): 명령 6 차원·ego_status 6 차원, 정규화 = B2D 계획 확산 (0,16)/(31,32), 재채점 = temp 2hz 궤적 P → spat 2m(선택)·temp 2hz logit.\n"
        "#   시작 = 이 사슬 1 단계 최종 EMA.\n"
        f"{IMP}\n{HEAD2}"
        'load_from = "./results/hipad_b2d_c2final_stage1_final_ema.pth"\n'
        'run_name = "hipad_b2d_c2final_stage2_ddp1"\n')),
    "sft_mcmc.py": dict(base="../v2_teacher/stage2/mcmc_sft/sft_mcmc.py", splits=("train",),
                        extra=dict(train='plan_sft_target_file="results/mcmc_sft_b2d/c2final_20261206/targets_mcmc.npz", '), head=(
        "# 수정(2026-12-06): B2D 통합 C2 최종 MCMC SFT — 새 파일(생성기). = ../v2_teacher/stage2/mcmc_sft/sft_mcmc.py(현재 레시피: 35,212 iter,\n"
        "#   Bench2DriveSFTDataset, ('temp','2hz') 묶음만 SFT 정답) + 같은 C2-RPE·C3-E. 디코더 = SparseOneDecoderDNC2RPEB2D(plan_sft_key_multi 지원,\n"
        "#   SparseOneDecoderB2DSFT 와 같은 규칙). 정답 = 이 사슬 2 단계 EMA 의 train 덤프로 같은 절차(gen_mcmc_targets_b2d.py 기본 인자). 시드 0.\n"
        + IMP + "\n" + HEAD2_SFT +
        'evaluation = dict(jsonfile_prefix="evaluation/hipad_b2d_c2final_stage3_sft_mcmc")\n'
        'load_from = "./results/hipad_b2d_c2final_stage2_final_ema.pth"\n'
        'run_name = "hipad_b2d_c2final_stage3_sft_mcmc"\n')),
    "test.py": dict(base="../v2_teacher/stage2/test_e3_nuim.py", splits=("val", "test"), head=(
        "# 수정(2026-12-06): B2D 통합 C2 최종 개방 루프 평가·덤프 config — 새 파일(생성기). = ../v2_teacher/stage2/test_e3_nuim.py(현행 순차 규약,\n"
        "#   장면 초기화 없음, 계획 평가만) + 같은 C2-RPE·C3-E. 기준 재채점 = 현행 B2D box(config 기본값 그대로). DN 끔.\n"
        f"{IMP}\n{HEAD2}")),
}


def pipelines(base_path, splits):
    c = Config.fromfile(os.path.join(OUT, base_path), import_custom_modules=False)
    out = {}
    for s in splits:
        pl = [dict(t) for t in c.data[s].pipeline]
        col = [t for t in pl if t["type"] == "Collect"]
        if len(col) != 1:
            raise RuntimeError(f"{base_path} {s}: Collect {len(col)} 개")
        mk = list(col[0]["meta_keys"])
        if "teacher_key" in mk:
            raise RuntimeError("이미 teacher_key 가 있다")
        col[0]["meta_keys"] = mk + ["teacher_key"]
        if not any(t["type"] == "LoadTeacherCacheB2D" for t in pl):
            raise RuntimeError(f"{base_path} {s}: LoadTeacherCacheB2D 없음")
        out[s] = [t.to_dict() if hasattr(t, "to_dict") else t for t in pl]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, spec in FILES.items():
        pls = pipelines(spec["base"], spec["splits"])
        lines = [l for l in spec["head"].splitlines()]
        # 머리 주석 다음 줄에 _base_ 를 둔다
        k = next(i for i, l in enumerate(lines) if not l.startswith("#"))
        lines.insert(k, f'_base_ = ["{spec["base"]}"]')
        data = ",\n".join(f"    {s}=dict({spec.get('extra', {}).get(s, '')}pipeline={pprint.pformat(pls[s], width=150, sort_dicts=False)})" for s in spec["splits"])
        lines.append("# 아래 data 블록 = 기반 config 파이프라인 + Collect meta_keys 'teacher_key'(생성기 출력, 손으로 고치지 말 것)")
        lines.append(f"data = dict(\n{data})")
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print("wrote", os.path.join(OUT, name))


if __name__ == "__main__":
    main()
