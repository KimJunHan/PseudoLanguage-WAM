# 수정(2026-12-03): 자차 속도 지름길 개방루프 반사실 진단(새 파일, 학습·평가 코드 무변경).
#   nuScenes val(교사 A 가 만든 val.B) 표본에서 영상·명령은 그대로 두고 교사 프롬프트의 자차 속도만 바꿔 교사를 다시 돌리고
#   (온라인 FastEngine, HUGSIM 어댑터와 같은 경로), 그 토큰을 학생(배포 B, hugsim_client.Student)에 넣어 계획 3 s 끝 거리를 잰다.
#   조건: cache(학습 캐시 토큰), v=실제, v∈{0,1,3,6,10}, unavailable(교사 SFT 문장 'Ego state: unavailable.').
#   학생 시간 메모리는 조건마다 초기화(장면 토큰·시각 분리) — HUGSIM step 0 과 같은 조건. nuScenes 학생은 자차 상태 직접 입력이 없다(D-E2).
import argparse, json, math, pickle, re, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hugsim_adapter"))
import hugsim_client as HC  # noqa: E402  (import 시 cwd → REPO)
import online_teacher_nusc as OT  # noqa: E402
import smoke_student_input as SM  # noqa: E402
import common as C1  # noqa: E402  (tools/vla_teacher, OT 가 path 추가)
import common_v2 as C2  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_bin", type=int, default=16)
    ap.add_argument("--speeds", default="0,1,3,6,10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    a = ap.parse_args()
    infos = pickle.load(open(f"data/infos/nuscenes_infos_{a.split}.pkl", "rb"))
    infos = infos["infos"] if isinstance(infos, dict) else infos
    idx_of = {x["token"]: i for i, x in enumerate(infos)}
    part = f"{a.split}.B"
    rows = [json.loads(l) for l in open("data/nuscenes/laq_cache/_index/teacher_A.jsonl") if f'"part": "{part}"' in l]
    toks = [r["token"] for r in rows]
    recs = {}
    for l in open(f"data/vla_teacher/v2/teacher_gt_{a.split}.jsonl"):
        r = json.loads(l)
        if r["token"] in set(toks[:0]) or True:
            recs[r["token"]] = r
    rng = np.random.default_rng(0)
    pick = []
    sp = np.array([recs[t]["ego_status"]["current"]["values"][0] if recs[t]["ego_status"]["available"] else -1 for t in toks])
    m = np.array([bool(np.asarray(infos[idx_of[t]]["gt_ego_fut_masks"]).all()) for t in toks])
    for lo, hi in [(0, 1.0), (1.0, 5.0), (5.0, 30.0)]:
        cand = np.where((sp >= lo) & (sp < hi) & m)[0]
        pick += list(rng.choice(cand, size=min(a.n_per_bin, len(cand)), replace=False))
    # 수정: 원본 data/qwen3d 코드북 경로 없음 → 재생성본(GT 토큰 복호 ADE 0.0186 m, 원 0.0183) 사용
    cb = C1.ActionCodebook("results/diag_teacher_cache_score_20261110/nusc_action_codebook_k2048_regen.npz")
    st = HC.Student(HC.DEF_CFG, HC.DEF_CKPT, HC.DEF_OPTS)
    t = OT.OnlineTeacherNusc(engine="fast", frame_dir=Path(a.out).parent / "cf_tmp")
    speeds = [float(x) for x in a.speeds.split(",")]
    out = open(a.out, "w")
    k = 0
    for n, j in enumerate(pick):
        tok = toks[j]; rec0 = recs[tok]; inf = infos[idx_of[tok]]
        gt = np.cumsum(np.asarray(inf["gt_ego_fut_trajs"]), 0)
        v0, acc, yaw = rec0["ego_status"]["current"]["values"]
        obs, cp = SM.to_obs(inf, True)
        for c in cp.values():
            it = c["intrinsic"]
            for key in ("cx", "cy"):
                it[key] /= 2
            it["W"], it["H"] = it["W"] / 2, it["H"] / 2
        cmd = int(np.argmax(inf["gt_ego_fut_cmd"]))
        conds = [("cache", None), ("v_true", v0)] + [(f"v={v:g}", v) for v in speeds] + [("unavail", "drop")]
        for name, v in conds:
            ans, tact = "", None
            if name == "cache":
                q = SM.load_q(tok)
            else:
                parts = C2.build_prompt_parts(rec0["command"]["id"], None if v == "drop" else (float(v), acc, yaw))
                user = C2.join_prompt(parts, drop_ego=(v == "drop"))
                r = dict(token=f"cf_{k:06d}", scene_token="cf", cams=list(rec0["cams"]), cams_prev=list(rec0["cams_prev"]),
                         prev_available=bool(rec0["prev_available"]), prompt=dict(user=user), prompt_parts=parts)
                hs, gen, tm = t(r)
                q = t.to_student(hs)
                txt = t.decode_text(gen)
                ans = " | ".join(x for x in txt.split("\n") if x.startswith("Intent"))
                acts = [int(x) for x in re.findall(r"<action_(\d+)>", txt)][-6:]
                if len(acts) == 6:
                    tact = cb.decode(acts)
            info = dict(cam_params=cp, ego_rot=[0.0, 0.0, 0.0], ego_pos=[0.0, 0.0, 0.0], _cam_rect=np.eye(4),
                        timestamp=1000.0 * (k + 1), command=cmd)
            data = st.build_input(obs, info, 700000 + k, q)
            data["img_metas"].data[0][0]["scene_token"] = f"cf_{k}"
            traj, _ = st.plan(data)
            row = dict(n=n, token=tok, cond=name, v_prompt=(None if v in (None, "drop") else float(v)), v_true=v0,
                       cmd=cmd, plan=np.asarray(traj).round(3).tolist(), gt=gt.round(3).tolist(),
                       teacher_act=None if tact is None else tact.round(3).tolist(), intent=ans)
            out.write(json.dumps(row) + "\n"); out.flush()
            k += 1
        print(f"[{n+1}/{len(pick)}] v0 {v0:.1f} gt_end {np.linalg.norm(gt[-1]):.1f}", flush=True)


if __name__ == "__main__":
    main()
