# 수정(2026-11-26): 사용자 지시 "교사 전체 SFT + 세계 모델 형식 재캐시 준비" — 새 파일(CPU). 사전 시험 gen_wm_data.py 의 W 행 규칙을 그대로 쓴다.
"""두 fold 의 본 교사 W 형식 자료(조건 없음 — WA 는 배포 때 자차 계획이 없으므로 캐시용 본 교사에서 쓰지 않는다).
수정(2026-11-26): 사용자 결정 "통합 형식" — --fmt v2(PCG v2 n=K·왼→오 + W 접미사, wm_v2_common) 추가, --wa 로 조건 드롭아웃 학습 행(train_<T>_WA)과
  계획 없음 생성 행(gen_<T>_WAdrop, 조건 줄 = PLAN_DROPPED — 배포 캐시 때 계획이 없음)을 함께 쓴다(WA 사전 시험 결과로 본 학습에 넣을지 결정). --fmt v1 = 종전과 같음.
출력 --out(기본 results/teacher_world_model_20261126/wm_full/data = v1)
  train_<T>.jsonl : train.<T> − holdout.<T> 의 모든 표본(stride 1) × 6 캠, 정답 포함(W 형식).
  hold_<T>.jsonl  : holdout.<T> 표본 × 6 캠(체크포인트 확인용 손실만).
  gen_<T>.jsonl   : 교사 <T> 가 생성할 표본 = assignment.teacher_<T>.generate(train.<other> + val.<other>) × 6 캠.
                    **정답 필드 없음**(answer 를 쓰지 않는다 — val 정답이 생성 경로에 들어갈 수 없게).
  stats.json      : 개수·해시·답 토큰 길이·max_new_tokens(train 정답 최대 × 1.3).
행 형식은 사전 시험과 같다: {token, scene, cam, imgs, has_prev, prompt, cond=None, answer?, n_obj?, box_index?, K, s2l_R, s2l_t}.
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
for p in ("tools/teacher_world_model/wm_pilot", "tools/teacher_world_model", "tools/teacher_geom_pilot", "tools/vla_teacher"):
    sys.path.insert(0, str(ROOT / p))
import wm_common as W  # noqa: E402
sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_full"))
import wm_v2_common as V  # noqa: E402
from common import fut_cum, future_complete  # noqa: E402
import pcg_common as P  # noqa: E402
from sft_common import BASE_QWEN, load_fold_split  # noqa: E402

OUT = ROOT / "results/teacher_world_model_20261126/wm_full/data"


def img_path(info, cam):
    p = info["cams"][cam]["data_path"]
    return str(ROOT / p[2:]) if p.startswith("./") else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_infos", default="data/infos/nuscenes_infos_train.pkl")
    ap.add_argument("--val_infos", default="data/infos/nuscenes_infos_val.pkl")
    ap.add_argument("--tok_every", type=int, default=10, help="답 토큰 길이는 표본 10 개마다 6 캠 모두로 잰다")
    ap.add_argument("--fmt", choices=["v1", "v2"], default="v1")
    ap.add_argument("--wa", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d, fpath = load_fold_split()
    sc = {f"{p}.{f}": set(d[p][f]["scenes"]) for p in ("train", "val", "holdout") for f in "AB"}
    # 로컬 산출물(이 저장소의 info pkl) — 외부 입력 아님
    infos = pickle.load(open(ROOT / a.train_infos, "rb"))["infos"] + pickle.load(open(ROOT / a.val_infos, "rb"))["infos"]
    by_scene = {}
    for i in infos:
        by_scene.setdefault(i["scene_token"], []).append(i)
    prev = {}
    for s, lst in by_scene.items():
        lst.sort(key=lambda x: x["timestamp"])
        for k, i in enumerate(lst):
            prev[i["token"]] = lst[k - 1] if k > 0 else None
    sel = lambda names: [i for s in sorted(by_scene) if any(s in sc[n] for n in names) for i in by_scene[s]]  # noqa: E731
    jobs = {}
    for T, O in (("A", "B"), ("B", "A")):
        jobs[f"train_{T}"] = ([i for i in sel([f"train.{T}"]) if i["scene_token"] not in sc[f"holdout.{T}"]], True)
        jobs[f"hold_{T}"] = (sel([f"holdout.{T}"]), True)
        jobs[f"gen_{T}"] = (sel([f"train.{O}", f"val.{O}"]), False)
        if a.wa:
            jobs[f"train_{T}_WA"] = (jobs[f"train_{T}"][0], True)
            jobs[f"gen_{T}_WAdrop"] = (jobs[f"gen_{T}"][0], False)
        tr = {i["scene_token"] for i in jobs[f"train_{T}"][0] + jobs[f"hold_{T}"][0]}
        if tr & {i["scene_token"] for i in jobs[f"gen_{T}"][0]}:
            raise RuntimeError(f"교사 {T}: 학습 장면이 생성 목록에 있다(fold 규칙 위반)")
        if tr & (sc["val.A"] | sc["val.B"]):
            raise RuntimeError(f"교사 {T}: val 장면이 학습 목록에 있다")
    objs_for = V.objects_for_cam if a.fmt == "v2" else P.objects_for_cam
    rng = np.random.default_rng(a.seed)
    n_gen = len({i["token"] for i in jobs["gen_A"][0]} | {i["token"] for i in jobs["gen_B"][0]})
    if n_gen != len(infos) or jobs["gen_A"][0] and {i["token"] for i in jobs["gen_A"][0]} & {i["token"] for i in jobs["gen_B"][0]}:
        raise RuntimeError(f"생성 배정 합 {n_gen} != 전체 {len(infos)} 또는 겹침")
    # a·w 정답은 학습 행(train.T − holdout.T, holdout.T) 상자에만 맞춘다 — 생성 행은 정답을 만들지 않는다
    need = {}
    for nm, (lst, with_ans) in jobs.items():
        if not with_ans:
            continue
        for info in lst:
            for cam in P.CAMS:
                for o in objs_for(info, cam):
                    key = (info["token"], o["box_index"])
                    if key not in need:
                        need[key] = W.gt_motion_prefix(info, o["box_index"])
    fk = [k for k, (vq, fut, mk) in need.items() if vq is not None and mk.sum() >= W.MIN_FUT_PTS]
    print(f"a·w 맞춤 {len(fk)} 상자", flush=True)
    Aa, Ww, res = W.fit_ctra(np.array([need[k][0] for k in fk]), np.array([need[k][1] for k in fk]), mask=np.array([need[k][2] for k in fk]))
    aw = {k: (Aa[n], Ww[n]) for n, k in enumerate(fk)}

    def rows_for(info, with_ans, mode):
        """mode: None(W) | 'wa_train'(조건 드롭아웃 W.COND_DROP, 자차 미래 불완전이면 항상 unavailable) | 'wa_drop'(PLAN_DROPPED)."""
        out = []
        pv = prev[info["token"]]
        if mode is None:
            cond = None
        elif mode == "wa_drop":
            cond = W.PLAN_DROPPED
        else:
            plan = fut_cum(info)[[1, 3, 5]] if future_complete(info) else None
            cond = W.plan_line(plan if (plan is not None and rng.random() >= W.COND_DROP) else None)
        bp = V.build_prompt if a.fmt == "v2" else W.build_prompt
        for cam in P.CAMS:
            c = info["cams"][cam]
            imgs = ([img_path(pv, cam)] if pv is not None else []) + [img_path(info, cam)]
            r = dict(token=info["token"], scene=info["scene_token"], cam=cam, imgs=imgs, has_prev=pv is not None,
                     prompt=bp(cam, pv is not None, cond), cond=cond, K=np.asarray(c["cam_intrinsic"]).tolist(),
                     s2l_R=np.asarray(c["sensor2lidar_rotation"]).tolist(), s2l_t=np.asarray(c["sensor2lidar_translation"]).tolist())
            if with_ans:
                objs = objs_for(info, cam)
                sfx = []
                for o in objs:
                    vq, fut, mk = need[(info["token"], o["box_index"])]
                    sfx.append(W.suffix(vq, *aw[(info["token"], o["box_index"])]) if (info["token"], o["box_index"]) in aw else W.suffix(vq, None, None))
                if a.fmt == "v2":
                    ans = V.format_answer(objs, sfx)
                else:
                    ans = "\n".join(P.format_answer([o]) + s for o, s in zip(objs, sfx)) if objs else "none"
                r.update(answer=ans, n_obj=len(objs), box_index=[o["box_index"] for o in objs])
            out.append(r)
        return out
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_QWEN)
    src_sha = {n: hashlib.sha256(open(ROOT / p, "rb").read()).hexdigest() for n, p in
               (("pcg_common", "tools/teacher_geom_pilot/pcg_common.py"), ("wm_common", "tools/teacher_world_model/wm_pilot/wm_common.py"))}
    src_sha["wm_v2_common"] = hashlib.sha256(open(ROOT / "tools/teacher_world_model/wm_full/wm_v2_common.py", "rb").read()).hexdigest()
    src_sha["pcg_common_v2"] = hashlib.sha256(open(ROOT / "tools/teacher2b_geom/pcgv2/pcg_common_v2.py", "rb").read()).hexdigest()
    stats = dict(fmt=a.fmt, wa=a.wa, seed=a.seed, src_sha256=src_sha, fold_file=fpath, fold_sha256=d["sha256"], n_boxes_fit=len(fk),
                 ctra_fit_residual=dict(p50=float(np.median(res)), p90=float(np.percentile(res, 90))))
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    for nm, (lst, with_ans) in jobs.items():
        mode = "wa_train" if nm.endswith("_WA") else ("wa_drop" if nm.endswith("_WAdrop") else None)
        n_rows = 0; lens = []; h = hashlib.sha256(); cnt = Counter()
        with open(out_dir / f"{nm}.jsonl", "w") as f:
            for k, info in enumerate(lst):
                for r in rows_for(info, with_ans, mode):
                    f.write(json.dumps(r) + "\n"); n_rows += 1
                    h.update(r["token"].encode()); h.update(r["cam"].encode())
                    if with_ans:
                        cnt[min(r["n_obj"], 20)] += 1
                        if k % a.tok_every == 0:
                            lens.append(len(tok(r["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]))
        st = dict(n_samples=len(lst), n_scenes=len({i["scene_token"] for i in lst}), n_rows=n_rows, rows_sha256=h.hexdigest(),
                  frac_has_prev=float(np.mean([prev[i["token"]] is not None for i in lst])))
        if lens:
            lens = np.array(lens)
            st["ans_tokens"] = dict(mean=float(lens.mean()), p99=float(np.percentile(lens, 99)), max=int(lens.max()))
        stats[nm] = st
        print(nm, json.dumps(st), flush=True)
    stats["max_new_tokens"] = int(np.ceil(1.3 * max(stats[f"train_{T}"]["ans_tokens"]["max"] for T in "AB")))
    json.dump(stats, open(out_dir / "stats.json", "w"), indent=1)
    print("max_new_tokens", stats["max_new_tokens"])


if __name__ == "__main__":
    main()
