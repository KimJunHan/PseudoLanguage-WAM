# 수정(2026-12-02): 새 파일 — 개선 교사 3 단 반영 ①(nuScenes 답 교체 재선별)의 표본 집합·생성 행·P3 깨끗한 부분집합 만들기. CPU.
#   사용자 결정(12-02 21시): "1번을 nuscenes 기반으로 빠르게 해보고 ..." — 설계 docs/teacher_staged_rollout_20261202.md.
"""개선 교사 후보(GeoPE·GRPO-Geo·grpo_prec)는 모두 sets.json 'train'(train.A − holdout.A, 325 장면) 행으로 학습됐다.
선별 표본이 그 장면에 있으면 교사 답이 학습 표본 위의 답(표본 안 답)이라 정확도가 부풀려진다 → 선별은 '교사 미학습 장면'만 쓴다.
  P3/P3b : results/nusc_trainsub/stride4 (175 장면 7,034 표본) ∩ 교사 미학습 장면
  L1     : select_splat_rescore.subset_indices(train, 10) (70 장면 2,818 표본) ∩ 교사 미학습 장면
  P1     : train 전체 28,130 + val 6,019 — ① 에서 제외(전 표본 생성 ≈ 100 GPU-h, §2.4)
출력 results/teacher_staged_rollout_20261202/
  token_sets.json, rows_1F.jsonl, rows_4F.jsonl(합집합 × 6 캠, gen_mf_data.rows_for 와 같은 행),
  subset_tclean/nuscenes_infos_train_s4_tclean.pkl, subset_tclean/trainsub_cfg_B.py,
  명령 'res <seed>' : P3 학생 예측(eval_s1_B_s<seed>) 을 깨끗한 부분집합으로 거른 res_dir(results.pkl·meta.json)."""
import json
import os
import pickle  # 프로젝트 내부 info·결과 pkl 만 읽는다(신뢰 자료)
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
OUT = os.path.join(ROOT, "results/teacher_staged_rollout_20261202")
SUB_PKL = os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
CLEAN = os.path.join(OUT, "subset_tclean")
CLEAN_PKL = os.path.join(CLEAN, "nuscenes_infos_train_s4_tclean.pkl")
SRC_RES = os.path.join(ROOT, "results/nusc_map_gap_gate_20261201/eval_s1_B_s{}")


def build():
    import tga_common as G
    import gen_mf_data as GM
    from tools.select_splat_rescore import subset_indices
    infos = G.load_infos(); chain = G.prev_chain(infos)
    sc = {i["token"]: i["scene_token"] for i in infos}
    teach_scenes = sorted({sc[t] for t in G.load_sets()["train"]})
    ts = set(teach_scenes)
    sub = pickle.load(open(SUB_PKL, "rb"))
    p3_all = [x["token"] for x in sub["infos"]]
    l1_all = [infos[i]["token"] for i in subset_indices(infos, 10)]
    p3 = [t for t in p3_all if sc[t] not in ts]; l1 = [t for t in l1_all if sc[t] not in ts]
    # 단언: 첫 표본(train 색인 0 장면)이 깨끗해야 L1 의 O 군 재현 검사(score_nusc: S[0].idx == 0)가 그대로 성립
    assert l1[0] == infos[0]["token"], "L1 첫 장면이 교사 학습 장면 — 재현 검사 설계 다시"
    assert p3[0] == p3_all[0], "P3 첫 장면이 교사 학습 장면"
    union = sorted(set(p3) | set(l1), key=lambda t: (sc[t], t))
    os.makedirs(CLEAN, exist_ok=True)
    keep = [x for x in sub["infos"] if sc[x["token"]] not in ts]
    pickle.dump(dict(infos=keep, metadata=sub["metadata"]), open(CLEAN_PKL, "wb"))
    r1, r4 = [], []
    for t in union:
        a4, a1 = GM.rows_for(t, chain, False); r4 += a4; r1 += a1
    for name, rows in (("rows_1F.jsonl", r1), ("rows_4F.jsonl", r4)):
        with open(os.path.join(OUT, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    d = dict(rule="교사(개선 후보 3 군) 학습 장면 = sets.json train 의 장면(325) 제외", teacher_train_scenes=len(teach_scenes),
             P3=p3, L1=l1, union=union,
             n=dict(P3_all=len(p3_all), P3=len(p3), P3_scenes=len({sc[t] for t in p3}), P3_scenes_all=len({sc[t] for t in p3_all}),
                    L1_all=len(l1_all), L1=len(l1), L1_scenes=len({sc[t] for t in l1}), L1_scenes_all=len({sc[t] for t in l1_all}),
                    union=len(union), rows_per_arm=len(r1)),
             gpu_h=dict(F1_at_1p753s=round(len(r1) * 1.753 / 3600, 1), F4_at_7p11s=round(len(r4) * 7.113 / 3600, 1)))
    json.dump(d, open(os.path.join(OUT, "token_sets.json"), "w"), indent=1)
    print(json.dumps(d["n"]), json.dumps(d["gpu_h"]))


def make_cfg():
    """학생 B 예측의 부분집합 평가 cfg(nusc_trainsub_eval 가 만든 것과 같은 형태, ann_file 만 깨끗한 pkl)."""
    src = open(os.path.join(SRC_RES.format(0), "trainsub_cfg.py")).read()
    old = "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl"
    assert src.count(old) == 2, "원본 cfg 형식 변경"
    dst = src.replace(old, os.path.relpath(CLEAN_PKL, ROOT)).replace(
        "# 수정(2026-11-24): tools/nusc_trainsub_eval.py 가 만든 파일",
        "# 수정(2026-12-02): teacher_staged_rollout token_sets.py 가 만든 사본(ann_file = 교사 미학습 장면 부분집합) — 원본은 tools/nusc_trainsub_eval.py 가 만든 파일")
    p = os.path.join(CLEAN, "trainsub_cfg_B.py"); open(p, "w").write(dst)
    return p


def make_res(seed):
    """P3 학생 예측 거르기: results.pkl 은 SUB_PKL infos 와 같은 순서의 목록(p3_refiner 단언과 같은 가정)."""
    src = SRC_RES.format(seed); dst = os.path.join(CLEAN, f"eval_s1_B_s{seed}")
    if os.path.exists(os.path.join(dst, "meta.json")):
        return dst
    for f in ("results.pkl", "meta.json"):
        if not os.path.exists(os.path.join(src, f)):
            raise FileNotFoundError(os.path.join(src, f))
    allinf = pickle.load(open(SUB_PKL, "rb"))["infos"]; clean = pickle.load(open(CLEAN_PKL, "rb"))["infos"]
    R = pickle.load(open(os.path.join(src, "results.pkl"), "rb"))
    assert len(R) == len(allinf)
    keep = {x["token"] for x in clean}
    idx = [i for i, x in enumerate(allinf) if x["token"] in keep]
    assert [allinf[i]["token"] for i in idx] == [x["token"] for x in clean]
    os.makedirs(dst, exist_ok=True)
    pickle.dump([R[i] for i in idx], open(os.path.join(dst, "results.pkl.tmp"), "wb"))
    m = json.load(open(os.path.join(src, "meta.json")))
    cfg = make_cfg()
    m.update(subset_cfg=os.path.relpath(cfg, ROOT), subset_pkl=os.path.relpath(CLEAN_PKL, ROOT), n=len(idx),
             n_scenes=len({x["scene_token"] for x in clean}), tclean=dict(src=os.path.relpath(src, ROOT), rule="교사 미학습 장면만"))
    os.replace(os.path.join(dst, "results.pkl.tmp"), os.path.join(dst, "results.pkl"))
    json.dump(m, open(os.path.join(dst, "meta.json"), "w"), indent=1)
    return dst


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build()
    elif a[0] == "res":
        print(make_res(int(a[1])))
