# 수정(2026-11-25): 사용자 지시 "언어 세계 모델 확장 — (1) 행동 조건 예측" — 새 파일(CPU 전용, 자료·정답 생성만).
"""교사 질문에 자차 행동(조건)을 넣고, 다른 물체의 1/2/3 s 미래를 그 조건 아래 답하게 하는 자료를 만든다.
설계·한계는 docs/teacher_world_model_ext_20261125.md §4. 요점:
  * 기록 자료에는 반사실(counterfactual)이 없다 — 다른 물체의 기록 미래는 기록된 자차 행동 아래에서 나왔다. 그래서 학습 정답은
    **기록 자차 미래를 조건으로 넣은 기록 미래**뿐이고(정답 값은 현 교사 정답과 같다), 조건 드롭아웃(p = 0.5, '사용 불가' 문장)으로
    한 모델이 무조건/조건 예측을 둘 다 하게 한다 → 조건 이득 = 오차(무조건) − 오차(조건)을 fold 밖 train 부분집합에서 잰다(상관 정보량).
  * 섭동 조건(멈춤·유지·가속)은 **정확도가 아니라 탐침**(민감도·불변성)으로만 쓴다: 상호작용 없는 물체(아래 정의)는 바뀌지 않아야 하고,
    자차 뒤 같은 차로 추종 차량은 자차가 멈추면 감속 쪽으로 바뀌어야 한다.
  * 상호작용 물체(사전 고정): barrier·traffic_cone 제외, 정답 칸의 gap_min3(GT 미래 기준 0–3 s 자차 상자와의 최소 간격, common_v2.agent_gap_series) ≤ 3.0 m.
조건 두 가지
  plan     : 'Ego plan: positions after 1, 2, 3 s SDD.D,SDD.D ...' (라이다 프레임 누적 m, 고정폭 → 토큰 수 고정)
  maneuver : 'Ego maneuver: <lon><lat>' (현 의도 토큰 4 × 5 = 20 이산 조건, 추론 때 조건별 답을 미리 캐시하기 쉬운 값싼 변형)
PCG(카메라별 접지) 형식 확장: 줄 끝에 ' v(SDD.D,SDD.D) f(SDD.D,SDD.D|SDD.D,SDD.D|SDD.D,SDD.D)' (라이다 BEV 속도 m/s, 1/2/3 s 누적 변위 m,
  미상 = 'v(na)' / 'f(na)'). 사전 시험 형식(pcg_common.LINE_RE)은 건드리지 않고 접미사만 따로 만들고 푼다.
사용: PYTHONPATH=. python tools/teacher_world_model/action_cond_qa.py --out results/teacher_world_model_20261125/action_cond_qa
"""
import argparse
import json
import os
import pickle
import random
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
sys.path.insert(0, ROOT)
import common_v2 as C2  # noqa: E402

INTERACT_GAP = 3.0
COND_DROP = 0.5
PLAN_DROPPED = "Ego plan: unavailable."
MAN_DROPPED = "Ego maneuver: unavailable."
COND_INSTRUCTION = (
    "Condition: the ego vehicle will follow the given ego plan (or maneuver). Predict every object's future 1, 2, 3 s "
    "displacement as it would unfold under that ego motion. If the condition is unavailable, predict the most likely future.")


def _sn(v):
    return C2._sn(C2._r1c(v, -99.9, 99.9, "plan"))


def ego_plan_line(fut3):
    """fut3 (3, 2) 라이다 누적 위치(1/2/3 s) 또는 None."""
    if fut3 is None:
        return PLAN_DROPPED
    return "Ego plan: positions after 1, 2, 3 s " + " ".join(f"{_sn(p[0])},{_sn(p[1])}" for p in fut3) + "."


def ego_maneuver_line(intent):
    if intent is None:
        return MAN_DROPPED
    return "Ego maneuver: " + C2.LON_TOK[intent["longitudinal"]] + C2.LAT_TOK[intent["lateral"]] + "."


_PLAN_RE = re.compile(r"^Ego plan: positions after 1, 2, 3 s ((?:[+-]\d\d\.\d,[+-]\d\d\.\d ?){3})\.$")


def parse_plan_line(s):
    if s == PLAN_DROPPED:
        return None
    m = _PLAN_RE.match(s)
    if not m:
        raise ValueError(f"plan 줄 형식: {s!r}")
    return np.array([[float(a) for a in q.split(",")] for q in m.group(1).split()], float)


def probe_plans(v0, T=(1.0, 2.0, 3.0), a_stop=3.0, a_acc=1.5):
    """탐침용 반사실 자차 계획(직진 가정, 라이다 +y). 정확도 채점에 쓰지 않는다."""
    def along(f):
        return np.array([[0.0, f(t)] for t in T])
    t_stop = v0 / a_stop if a_stop > 0 else 0.0
    stop = along(lambda t: v0 * min(t, t_stop) - 0.5 * a_stop * min(t, t_stop) ** 2)
    keep = along(lambda t: v0 * t)
    acc = along(lambda t: v0 * t + 0.5 * a_acc * t * t)
    return dict(stop=stop, keep=keep, accelerate=acc)


def pcg_motion_suffix(info, j):
    """GT 상자 j 의 속도·1/2/3 s 누적 변위 → PCG 줄 접미사(라이다 BEV). 미상 = na."""
    v = np.asarray(info["gt_velocity"], float)[j]
    vs = "v(na)" if not np.isfinite(v).all() else f"v({_sn(v[0])},{_sn(v[1])})"
    F = np.asarray(info["gt_agent_fut_trajs"], float)[j]; M = np.asarray(info["gt_agent_fut_masks"])[j]
    if not (M[:6] == 1).all():
        fs = "f(na)"
    else:
        cum = F[:6].cumsum(0)
        fs = "f(" + "|".join(f"{_sn(cum[h, 0])},{_sn(cum[h, 1])}" for h in C2.FUT_STEPS) + ")"
    return f" {vs} {fs}"


_SUF_RE = re.compile(r" v\((na|[+-]\d\d\.\d,[+-]\d\d\.\d)\) f\((na|[+-]\d\d\.\d,[+-]\d\d\.\d\|[+-]\d\d\.\d,[+-]\d\d\.\d\|[+-]\d\d\.\d,[+-]\d\d\.\d)\)$")


def parse_pcg_motion_suffix(line):
    """반환 (앞부분(기존 PCG 줄), v (2,) 또는 None, f (3,2) 또는 None). 형식이 틀리면 ValueError."""
    m = _SUF_RE.search(line)
    if not m:
        raise ValueError(f"PCG 운동 접미사 형식: {line[-80:]!r}")
    v = None if m.group(1) == "na" else np.array([float(x) for x in m.group(1).split(",")])
    f = None if m.group(2) == "na" else np.array([[float(x) for x in q.split(",")] for q in m.group(2).split("|")])
    return line[:m.start()], v, f


def make_record(r, mode, rng):
    """teacher_gt_train.jsonl 한 줄 → 조건 붙은 SFT 레코드. 정답(answer)은 바꾸지 않는다(기록 미래 = 기록 자차 아래 미래)."""
    tg = r["targets"]
    drop = rng.random() < COND_DROP
    if mode == "plan":
        fut = None if (drop or not tg["future_complete"]) else np.asarray(tg["fut_traj"], float)[[1, 3, 5]]
        cond = ego_plan_line(fut)
    else:
        cond = ego_maneuver_line(None if (drop or not tg["future_complete"]) else tg["intent"])
    prompt = dict(r["prompt"], user=r["prompt"]["user"] + "\n" + COND_INSTRUCTION + "\n" + cond)   # system 은 그대로, user 끝에 조건 줄
    # 고정물(barrier·traffic_cone)은 반응하는 행위자가 아니므로 상호작용 판정 대상 밖(None)
    inter = [None if (o.get("gap_min3") is None or o["name"] in ("barrier", "traffic_cone")) else bool(o["gap_min3"] <= INTERACT_GAP)
             for o in tg["objects"]]
    dropped = cond.endswith("unavailable.")
    # 수정(2026-11-25): 검토 B — 조건이 있으면 정답의 Intent·Action 줄은 조건(기록 자차 미래·의도)의 복사라 손실에서 뺀다(누설 차단).
    lm = list(r["loss_mask_spans"])
    if not dropped:
        lm = C2.merge_spans(lm + [r["answer_spans"]["lines"]["intent"], r["answer_spans"]["lines"]["action"]])
    # 수정(2026-11-25): 검토 B — SFT 적재기(sft_common.build_user_text)는 prompt_parts 로 질문을 다시 만들므로 조건 줄을 parts 에도 넣는다.
    #   토큰 단위 구간(loss_mask_token_spans)은 질문 길이가 바뀌어 다시 계산해야 한다 → None + 표시(학습 전 토크나이저로 재계산 필수).
    parts = dict(r["prompt_parts"], condition=COND_INSTRUCTION + "\n" + cond)
    out = {k: v for k, v in r.items() if k not in ("prompt", "prompt_parts", "loss_mask_spans", "loss_mask_token_spans", "targets")}
    out.update(prompt=prompt, prompt_parts=parts, loss_mask_spans=lm, loss_mask_token_spans=None, token_spans_need_recompute=True,
               condition_mode=mode, condition_dropped=dropped, condition_line=cond, slot_interacting=inter)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_examples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    infos = {i["token"]: i for i in pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]}
    st = dict(n=0, n_fut_complete=0, slots=0, slots_interacting=0, slots_inter_na=0, plan_roundtrip_err=0.0,
              pcg_suffix_roundtrip_fail=0, pcg_objs=0, cond_dropped={"plan": 0, "maneuver": 0},
              interacting_by_class={}, probe_v0=[])
    ex = {"plan": open(os.path.join(a.out, "examples_plan.jsonl"), "w"), "maneuver": open(os.path.join(a.out, "examples_maneuver.jsonl"), "w")}
    for line in open(os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_train.jsonl")):
        r = json.loads(line)
        st["n"] += 1
        tg = r["targets"]; st["n_fut_complete"] += bool(tg["future_complete"])
        for mode in ("plan", "maneuver"):
            rec = make_record(r, mode, rng)
            st["cond_dropped"][mode] += rec["condition_dropped"]
            if mode == "plan" and not rec["condition_dropped"]:
                back = parse_plan_line(rec["condition_line"])
                st["plan_roundtrip_err"] = max(st["plan_roundtrip_err"], float(np.abs(back - np.asarray(tg["fut_traj"])[[1, 3, 5]]).max()))
            if st["n"] <= a.n_examples:
                ex[mode].write(json.dumps(rec, ensure_ascii=False) + "\n")
        for o, it in zip(tg["objects"], make_record(r, "plan", random.Random(0))["slot_interacting"]):
            st["slots"] += 1
            if it is None:
                st["slots_inter_na"] += 1
            elif it:
                st["slots_interacting"] += 1
                st["interacting_by_class"][o["name"]] = st["interacting_by_class"].get(o["name"], 0) + 1
        # PCG 접미사 왕복(정답 상자 전부)
        info = infos[r["token"]]
        for j in range(len(info["gt_boxes"])) if st["n"] <= 2000 else []:
            st["pcg_objs"] += 1
            s = "X" + pcg_motion_suffix(info, j)
            try:
                _, v, f = parse_pcg_motion_suffix(s)
                vv = np.asarray(info["gt_velocity"], float)[j]
                if v is not None and np.abs(v - np.round(vv, 1)).max() > 0.051:
                    st["pcg_suffix_roundtrip_fail"] += 1
                if f is not None:   # 수정(2026-11-25): 검토 B — 변위도 왕복 검사
                    cum = np.asarray(info["gt_agent_fut_trajs"], float)[j][:6].cumsum(0)[list(C2.FUT_STEPS)]
                    if np.abs(f - cum).max() > 0.051:
                        st["pcg_suffix_roundtrip_fail"] += 1
            except ValueError:
                st["pcg_suffix_roundtrip_fail"] += 1
        if st["n"] <= a.n_examples and tg["future_complete"]:
            st["probe_v0"].append(float(tg["label_v0"]))
    for f in ex.values():
        f.close()
    st["frac_interacting"] = st["slots_interacting"] / max(st["slots"] - st["slots_inter_na"], 1)
    st["probe_v0"] = dict(n=len(st["probe_v0"]), mean=float(np.mean(st["probe_v0"])) if st["probe_v0"] else None)
    st["example_probe_plans_v0_8"] = {k: v.tolist() for k, v in probe_plans(8.0).items()}
    json.dump(st, open(os.path.join(a.out, "stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: st[k] for k in ("n", "n_fut_complete", "slots", "slots_interacting", "frac_interacting",
                                          "plan_roundtrip_err", "pcg_suffix_roundtrip_fail", "pcg_objs", "cond_dropped")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
