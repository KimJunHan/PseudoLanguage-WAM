# 수정(2026-11-26): tools/teacher_geom_pilot/gen_pcg_data.py 의 사본 — PCG v2 형식(pcg_common_v2)·v2 자료 경로만 바꿈(그 밖 동일). 원본은 건드리지 않음.
# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. PCG 교사 SFT 정답·평가 목록 생성(CPU).
"""출력(results/teacher2b_geom_20261126/pcgv2/data/)
  train_foldA.jsonl : fold A 학습 장면(train.A − holdout.A, fold_split.json)의 표본 × 6 캠 → SFT 정답(--stride 로 장면 안 표본 간격)
  eval_trainsubB.jsonl : train 부분집합(장면 4 번째마다) ∩ train.B 장면의 모든 표본 × 6 캠 (fold A 교사에게 미학습)
  stats.json : 표본·장면 수, 캠별 물체 수 분포, 장면 겹침 검사(학습 ∩ 평가 = ∅ 이어야 함 — 아니면 예외)
한 줄 = {token, scene, cam, img, answer, n_obj, K, s2l_R, s2l_t}  (K·외부행렬 = 3D 복원용, 추론 때도 있는 값)
"""
import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # 수정: 사본 위치가 한 단계 깊음
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common_v2 as P  # noqa: E402  # 수정(2026-11-26): v2 형식(개수 먼저·u 순서)
from sft_common import load_fold_split  # noqa: E402

OUT = ROOT / "results/teacher2b_geom_20261126/pcgv2/data"


def rows_for(info):
    out = []
    for cam in P.CAMS:
        c = info["cams"][cam]
        objs = P.objects_for_cam(info, cam)
        img = c["data_path"]
        img = str(ROOT / img[2:]) if img.startswith("./") else img
        out.append(dict(token=info["token"], scene=info["scene_token"], cam=cam, img=img, answer=P.format_answer(objs),
                        n_obj=len(objs), K=np.asarray(c["cam_intrinsic"]).tolist(),
                        s2l_R=np.asarray(c["sensor2lidar_rotation"]).tolist(),
                        s2l_t=np.asarray(c["sensor2lidar_translation"]).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_infos", default="data/infos/nuscenes_infos_train.pkl")
    ap.add_argument("--sub_infos", default="results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
    ap.add_argument("--stride", type=int, default=1, help="fold A 학습 장면 안 표본 간격(1 = 전부)")
    a = ap.parse_args()
    d, fpath = load_fold_split()
    A = set(d["train"]["A"]["scenes"]); B = set(d["train"]["B"]["scenes"]); hA = set(d["holdout"]["A"]["scenes"])
    trainA = A - hA
    infos = pickle.load(open(ROOT / a.train_infos, "rb"))["infos"]
    sub = pickle.load(open(ROOT / a.sub_infos, "rb"))["infos"]
    OUT.mkdir(parents=True, exist_ok=True)
    stats = dict(fold_file=fpath, fold_sha256=d["sha256"], stride=a.stride)
    # 학습: 장면별 시간순 표본 중 stride 간격
    per_scene = {}
    for i in infos:
        if i["scene_token"] in trainA:
            per_scene.setdefault(i["scene_token"], []).append(i)
    tr = []
    for s in sorted(per_scene):
        lst = sorted(per_scene[s], key=lambda x: x["timestamp"])
        tr += lst[::a.stride]
    ev = [i for i in sub if i["scene_token"] in B]
    tr_sc = {i["scene_token"] for i in tr}; ev_sc = {i["scene_token"] for i in ev}
    if tr_sc & ev_sc or tr_sc & B or ev_sc & A:
        raise RuntimeError(f"장면 겹침: 학습∩평가 {len(tr_sc & ev_sc)}, 학습∩B {len(tr_sc & B)}, 평가∩A {len(ev_sc & A)}")
    for name, lst in (("train_foldA", tr), ("eval_trainsubB", ev)):
        cnt = Counter(); n_rows = 0
        h = hashlib.sha256()
        with open(OUT / f"{name}.jsonl", "w") as f:
            for info in lst:
                for r in rows_for(info):
                    f.write(json.dumps(r) + "\n"); n_rows += 1; cnt[r["n_obj"]] += 1
                    h.update(r["token"].encode()); h.update(r["cam"].encode())
        nobj = np.repeat(list(cnt.keys()), list(cnt.values()))
        stats[name] = dict(n_samples=len(lst), n_scenes=len({i["scene_token"] for i in lst}), n_rows=n_rows,
                           obj_per_cam_mean=float(nobj.mean()), obj_per_cam_p99=float(np.percentile(nobj, 99)),
                           obj_per_cam_max=int(nobj.max()), frac_empty=float((nobj == 0).mean()),
                           rows_sha256=h.hexdigest())
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
