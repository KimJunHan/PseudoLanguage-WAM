# 수정(2026-11-26): 사용자 지시 "2B 세계 모델 SFT 사전 시험" — 새 파일. 학습·평가 목록 생성(CPU).
"""출력 results/teacher_world_model_20261126/wm_pilot/data/
  train_W.jsonl   : fold A 학습 장면(train.A − holdout.A) 표본, 장면 안 시간순 --train_stride 간격 × 6 캠. 조건 없음.
  train_WA.jsonl  : 같은 행, 질문에 조건 지시 + 'Ego plan' 줄(기록 자차 1/2/3 s, 드롭아웃 0.5 / 자차 미래 불완전이면 항상 unavailable).
  eval_W.jsonl, eval_WA_gt.jsonl, eval_WA_drop.jsonl : E = train 부분집합(장면 4 번째마다) ∩ train.B, 장면 안 --eval_stride 간격 × 6 캠
                    (fold A 교사에게 미학습 — val 미사용). WA_gt = 기록 계획 조건, WA_drop = unavailable.
  eval_WA_probe.jsonl : E 표본 중 앞 --n_probe(토큰 해시 순) × {CAM_FRONT, CAM_BACK} × {stop, keep, accelerate} 탐침 계획(정확도 채점 안 함).
  stats.json : 개수, 장면 겹침 검사(겹치면 예외), a·w 맞춤 잔차(정답 CTRA 하한), 답 토큰 길이 분포.
한 행 = {token, scene, cam, imgs[(이전,) 현재], has_prev, prompt, cond, answer, n_obj, box_index, K, s2l_R, s2l_t}
"""
import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_pilot"))
sys.path.insert(0, str(ROOT / "tools/teacher_world_model"))
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import wm_common as W  # noqa: E402
import pcg_common as P  # noqa: E402
from common import fut_cum, future_complete  # noqa: E402
from sft_common import BASE_QWEN, load_fold_split  # noqa: E402

OUT = ROOT / "results/teacher_world_model_20261126/wm_pilot/data"


def img_path(info, cam):
    p = info["cams"][cam]["data_path"]
    return str(ROOT / p[2:]) if p.startswith("./") else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_infos", default="data/infos/nuscenes_infos_train.pkl")
    ap.add_argument("--sub_infos", default="results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
    ap.add_argument("--train_stride", type=int, default=6)
    ap.add_argument("--eval_stride", type=int, default=4)
    ap.add_argument("--n_probe", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d, fpath = load_fold_split()
    A = set(d["train"]["A"]["scenes"]); B = set(d["train"]["B"]["scenes"]); hA = set(d["holdout"]["A"]["scenes"])
    trainA = A - hA
    # 로컬 산출물(이 저장소의 info pkl) — 외부 입력 아님
    infos = pickle.load(open(ROOT / a.train_infos, "rb"))["infos"]
    sub_tok = {i["token"] for i in pickle.load(open(ROOT / a.sub_infos, "rb"))["infos"]}
    by_scene = {}
    for i in infos:
        by_scene.setdefault(i["scene_token"], []).append(i)
    prev = {}
    for s, lst in by_scene.items():
        lst.sort(key=lambda x: x["timestamp"])
        for k, i in enumerate(lst):
            prev[i["token"]] = lst[k - 1] if k > 0 else None
    tr, ev = [], []
    for s in sorted(by_scene):
        lst = by_scene[s]
        if s in trainA:
            tr += lst[::a.train_stride]
        elif s in B:
            ev += [i for i in lst if i["token"] in sub_tok][::a.eval_stride]
    tr_sc = {i["scene_token"] for i in tr}; ev_sc = {i["scene_token"] for i in ev}
    if tr_sc & ev_sc or tr_sc & B or ev_sc & A:
        raise RuntimeError("장면 겹침(학습 ∩ 평가 / fold 규칙)")
    # a·w 정답: (표본, 상자) 단위로 한 번에 맞춘다
    need = {}
    for info in tr + ev:
        for cam in P.CAMS:
            for o in P.objects_for_cam(info, cam):
                key = (info["token"], o["box_index"])
                if key not in need:
                    need[key] = W.gt_motion_prefix(info, o["box_index"])   # 검토 A M2: 앞쪽 유효 미래로 맞춤
    fk = [k for k, (vq, fut, mk) in need.items() if vq is not None and mk.sum() >= W.MIN_FUT_PTS]
    V = np.array([need[k][0] for k in fk]); F = np.array([need[k][1] for k in fk]); MK = np.array([need[k][2] for k in fk])
    print(f"a·w 맞춤 {len(fk)} 상자 (3 s 완전 {int(MK.all(1).sum())})", flush=True)
    Aa, Ww, res = W.fit_ctra(V, F, mask=MK)
    aw = {k: (Aa[n], Ww[n], res[n]) for n, k in enumerate(fk)}
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    def rows_for(info, cond_mode):
        """cond_mode: None(W) | 'train'(드롭아웃) | 'gt' | 'drop' | ('probe', 이름, fut3)."""
        out = []
        pv = prev[info["token"]]
        fc = future_complete(info)
        plan = fut_cum(info)[[1, 3, 5]] if fc else None
        if cond_mode is None:
            cond = None
        elif cond_mode == "train":
            cond = W.plan_line(plan if (plan is not None and rng.random() >= W.COND_DROP) else None)
        elif cond_mode == "gt":
            cond = W.plan_line(plan)
        elif cond_mode == "drop":
            cond = W.PLAN_DROPPED
        else:
            cond = W.plan_line(cond_mode[2])
        for cam in P.CAMS:
            objs = P.objects_for_cam(info, cam)
            lines = []
            for o in objs:
                vq, fut, mk = need[(info["token"], o["box_index"])]
                if vq is not None and mk.sum() >= W.MIN_FUT_PTS:
                    aa, ww, _ = aw[(info["token"], o["box_index"])]
                    sfx = W.suffix(vq, aa, ww)
                else:
                    sfx = W.suffix(vq, None, None)
                lines.append(P.format_answer([o]) + sfx)
            ans = "\n".join(lines) if lines else "none"
            c = info["cams"][cam]
            imgs = ([img_path(pv, cam)] if pv is not None else []) + [img_path(info, cam)]
            out.append(dict(token=info["token"], scene=info["scene_token"], cam=cam, imgs=imgs, has_prev=pv is not None,
                            prompt=W.build_prompt(cam, pv is not None, cond), cond=cond, answer=ans, n_obj=len(objs),
                            box_index=[o["box_index"] for o in objs], K=np.asarray(c["cam_intrinsic"]).tolist(),
                            s2l_R=np.asarray(c["sensor2lidar_rotation"]).tolist(),
                            s2l_t=np.asarray(c["sensor2lidar_translation"]).tolist()))
        return out
    import hashlib as _h
    src_sha = {n: _h.sha256(open(ROOT / p, "rb").read()).hexdigest() for n, p in
               (("pcg_common", "tools/teacher_geom_pilot/pcg_common.py"), ("wm_common", "tools/teacher_world_model/wm_pilot/wm_common.py"))}
    stats = dict(src_sha256=src_sha, fold_file=fpath, fold_sha256=d["sha256"], train_stride=a.train_stride, eval_stride=a.eval_stride,
                 n_boxes_fit=len(fk), ctra_fit_residual_3s=dict(p50=float(np.median(res)), p90=float(np.percentile(res, 90)),
                                                              p99=float(np.percentile(res, 99))))
    full = MK.all(1); res = res[full]; V = V[full]   # 하한 보고는 3 s 완전 상자만(평가 모집단과 같게)
    stats["ctra_fit_residual_3s"] = dict(p50=float(np.median(res)), p90=float(np.percentile(res, 90)), p99=float(np.percentile(res, 99)))
    mv = np.hypot(V[:, 0], V[:, 1]) >= 1.0
    stats["ctra_fit_residual_3s_moving"] = dict(n=int(mv.sum()), p50=float(np.median(res[mv])), p90=float(np.percentile(res[mv], 90)))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_QWEN)
    probe_set = sorted(ev, key=lambda i: hashlib.sha256(i["token"].encode()).hexdigest())[:a.n_probe]
    import action_cond_qa as AC
    jobs = [("train_W", tr, None), ("train_WA", tr, "train"), ("eval_W", ev, None), ("eval_WA_gt", ev, "gt"), ("eval_WA_drop", ev, "drop")]
    for name, lst, mode in jobs:
        n_rows = 0; cnt = Counter(); lens = []; h = hashlib.sha256(); ncond = Counter()
        with open(OUT / f"{name}.jsonl", "w") as f:
            for info in lst:
                for r in rows_for(info, mode):
                    f.write(json.dumps(r) + "\n"); n_rows += 1; cnt[r["n_obj"]] += 1
                    h.update(r["token"].encode()); h.update(r["cam"].encode())
                    ncond["none" if r["cond"] is None else ("dropped" if r["cond"] == W.PLAN_DROPPED else "plan")] += 1
                    if name.startswith("eval_W") or (n_rows // 6) % 10 == 0:
                        lens.append(len(tok(r["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]))   # 학습은 표본 단위(n_rows % 60)로 6 캠 모두
        lens = np.array(lens)
        stats[name] = dict(n_samples=len(lst), n_scenes=len({i["scene_token"] for i in lst}), n_rows=n_rows,
                           frac_has_prev=float(np.mean([prev[i["token"]] is not None for i in lst])),
                           cond=dict(ncond), ans_tokens=dict(mean=float(lens.mean()), p99=float(np.percentile(lens, 99)),
                                                             max=int(lens.max())), rows_sha256=h.hexdigest())
        print(name, json.dumps(stats[name]), flush=True)
    n_probe = 0
    with open(OUT / "eval_WA_probe.jsonl", "w") as f:
        for info in probe_set:
            if not future_complete(info):
                continue
            v0 = float(np.linalg.norm(fut_cum(info)[0])) / 0.5   # 탐침 속력(정확도 채점 아님 — 기록 첫 0.5 s 로 근사)
            for pn, p3 in AC.probe_plans(v0).items():
                for r in rows_for(info, ("probe", pn, p3)):
                    if r["cam"] in ("CAM_FRONT", "CAM_BACK"):
                        r["probe"] = pn; f.write(json.dumps(r) + "\n"); n_probe += 1
    stats["eval_WA_probe"] = dict(n_rows=n_probe)
    # 생성 상한: 평가 정답 최대 토큰 × 1.3(상한에 닿는 행은 hit_max 로 기록·채점 — 버리지 않음)
    stats["max_new_tokens"] = int(np.ceil(1.3 * max(stats[k]["ans_tokens"]["max"] for k in ("eval_W", "eval_WA_gt", "eval_WA_drop"))))
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    print(json.dumps({k: stats[k] for k in ("n_boxes_fit", "ctra_fit_residual_3s", "ctra_fit_residual_3s_moving", "max_new_tokens")}))


if __name__ == "__main__":
    main()
