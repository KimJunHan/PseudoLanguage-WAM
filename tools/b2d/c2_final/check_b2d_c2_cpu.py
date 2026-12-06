# 수정(2026-12-06): B2D 통합 C2 최종 준비 검사(CPU, 새 파일). 결과는 JSON 으로 stdout.
#   1) config 4 개 Config.fromfile·핵심 값(fp16 ×32, 디코더 type, 반복 수, meta_keys teacher_key)
#   2) 교사 기하 커버리지: train·val info 모든 프레임 → LoadTeacherCacheB2D 와 같은 규칙(b2d_keyframe_for, stride 5)의 키프레임 키가
#      교사 기하 npz·교사 캐시 색인(context 폴더)에 모두 있는지
#   3) 데이터셋 순서: split_group 5 재배열 뒤 같은 folder 안 이웃 색인 frame_idx 간격(= gt_agent_fut_trajs 한 칸) 분포
#   4) 장 함수 동일성: b2d_field_rows == navsim_teacher_field 계산부(같은 행, 임시 npz), 보상 사본 == 빌더 함수
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/c2_final/check_b2d_c2_cpu.py
import collections
import json
import os
import pickle
import sys
import tempfile

import numpy as np
from mmcv import Config

ROOT = os.getcwd()
D = "configs/b2d/c2_final_20261206"
GEOM = "results/ggs_b2d_20261201/teacher_geom_b2d.npz"
CALIB = "results/ggs_b2d_20261201/calib_teacher_geom_b2d.json"


def clip_name(folder):
    return os.path.basename(str(folder).rstrip("/"))


def main():
    out = {}
    # 1) config
    cf = {}
    for n in ["stage1_train_ddp1.py", "stage2_train_ddp1.py", "sft_mcmc.py", "test.py"]:
        c = Config.fromfile(os.path.join(D, n))
        h = c.model.head.onedecoder_head
        mk = {s: [t for t in c.data[s].pipeline if t["type"] == "Collect"][0]["meta_keys"] for s in ("train", "test") if "pipeline" in c.data[s]}
        cf[n] = dict(type=h.type, fp16=c.get("fp16"), max_iters=c.runner.max_iters, bs=c.data.samples_per_gpu,
                     cum=c.optimizer_config.get("cumulative_iters"), lr=c.optimizer.lr, dn=h.get("det_denoising"),
                     teacher_key={s: ("teacher_key" in v) for s, v in mk.items()}, load_from=c.get("load_from"),
                     pd=(h.get("plan_diffusion") or {}).get("type"), ds=c.data.train.type)
    out["configs"] = cf
    # 2) 커버리지
    sys.path.insert(0, ROOT)
    from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading_b2d import b2d_keyframe_for
    z = np.load(GEOM)
    gk = set(str(t) for t in z["tokens"])
    kfs = collections.defaultdict(list)
    for t in gk:
        c, _, k = t.rpartition("/"); kfs[c].append(int(k))
    kfs = {c: sorted(v) for c, v in kfs.items()}
    ctx_idx = set()
    import glob
    for f in glob.glob("data/bench2drive/laq_cache/_index/teacher_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            ctx_idx.add(r.get("token") or r.get("key"))
    cov = {}
    for sp in ("train", "val"):
        infos = pickle.load(open(f"data/infos/b2d_infos_{sp}.pkl", "rb"))
        miss_g, miss_c, ages = 0, 0, collections.Counter()
        for i in infos:
            c = clip_name(i["folder"]); f = int(i["frame_idx"])
            kf = b2d_keyframe_for(kfs.get(c, []), f, 5)
            if kf is None:
                miss_g += 1; continue
            ages[f - kf] += 1
            if f"{c}/{kf:05d}" not in ctx_idx:
                miss_c += 1
        cov[sp] = dict(frames=len(infos), no_geom_keyframe=miss_g, key_not_in_cache_index=miss_c, age_hist=dict(sorted(ages.items())))
        # 3) split_group 5 재배열 이웃 간격
        g = []
        for s in range(5):
            g.extend(infos[s::5])
        gaps = collections.Counter()
        for a, b in zip(g[:-1], g[1:]):
            if a["folder"] == b["folder"]:
                gaps[int(b["frame_idx"]) - int(a["frame_idx"])] += 1
        cov[sp]["split5_neighbor_gap"] = dict(gaps.most_common(5))
    out["coverage"] = cov
    out["cache_index_n"] = len(ctx_idx)
    # 4) 장 함수 동일성
    from projects.mmdet3d_plugin.models.decoder.c2_b2d import c2_b2d_decoder as B
    from projects.mmdet3d_plugin.models.decoder.c2_navsim.c2_navsim_decoder import navsim_teacher_field
    sys.path.insert(0, os.path.join(ROOT, "tools", "b2d", "ggs"))
    import build_teacher_geom_b2d as BG
    rng = np.random.default_rng(0); rows = rng.choice(len(z["tokens"]), 500, replace=False)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "g.npz")
        np.savez(p, tokens=z["tokens"][rows], obj=z["obj"][rows], mp=z["mp"][rows])
        _, ref = navsim_teacher_field(p, CALIB)
    mine = B.b2d_field_rows(z["obj"][rows], z["mp"][rows], json.load(open(CALIB))["calib"])
    out["field_equal_max_abs"] = {k: float(np.abs(mine[k].astype(np.float32) - ref[k]).max()) for k in ref}
    d = 0.0
    for i in rows[:100]:
        T = np.eye(4); a = rng.uniform(-0.3, 0.3); T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]; T[:2, 3] = rng.uniform(-3, 3, 2)
        o1, m1 = B.compensate_geom(z["obj"][i], z["mp"][i], B.lidar_to_flu_T(T))
        o2, m2 = BG.compensate_geom(z["obj"][i], z["mp"][i], BG.lidar_to_flu_T(T))
        d = max(d, float(np.nanmax(np.abs(np.nan_to_num(o1) - np.nan_to_num(o2)))), float(np.nanmax(np.abs(np.nan_to_num(m1) - np.nan_to_num(m2)))))
    out["compensate_equal_max_abs"] = d
    # 라이다 회전: 점 (x_e, y_e) → (−y_e, x_e), 역공분산 일관성(마할라노비스 거리 보존)
    f = {k: v[:3] for k, v in mine.items()}
    fl = B.flu_to_lidar_field(f)
    q = rng.normal(size=(3, 20, 2)) * 5
    def mah(mu, ic, x):
        dd = x - mu; return ic[..., 0] * dd[..., 0] ** 2 + 2 * ic[..., 1] * dd[..., 0] * dd[..., 1] + ic[..., 2] * dd[..., 1] ** 2
    out["lidar_rot_mahal_max_abs"] = float(np.abs(mah(f["mu"], f["icov"], f["mu"] + q) - mah(fl["mu"], fl["icov"], fl["mu"] + q @ B.R_L_E.T)).max())
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
