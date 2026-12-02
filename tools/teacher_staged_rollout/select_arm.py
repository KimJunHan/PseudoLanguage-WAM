# 수정(2026-12-02): 새 파일 — 개선 교사 군 판정 파일 읽기 → 통과 군·선택(사전 등록 docs/teacher_staged_rollout_20261202.md §3). CPU.
"""군과 판정 출처(사전 등록 그대로, 이 도구는 읽기만):
  geo  : judge_tsi.json arm_verdict.geo.PASS   (§5 PREREG cc5203ac…)
  grpo : judge_tsi.json arm_verdict.grpo.PASS
  prec : judge_prec.json verdict.PASS          (§9 PREREG2 619a126f…)
판정 파일 위치: 정본(results/teacher_spatial_improve_20261202/judge_*.json)이 그 군을 'missing' 아니게 담고 있으면 정본,
  아니면 이 체인이 돌린 사본(results/teacher_staged_rollout_20261202/judge/judge_*.json). 판정 규칙·문턱은 원 도구 그대로.
선택(여러 군 통과 시): E1000(E 를 sha1 순 앞 1,000 — 세 군 공통 집합, train.B) 위에서 짝 BEV 위치 오차 평균(같은 GT 짝, 2 m 클래스별 탐욕)
  이 가장 작은 군; 동률(차 < 0.01 m)이면 후보 전체 재현율(2 m)이 높은 군; 그래도 같으면 geo > grpo > prec(생성 비용 낮은 순).
  val·선별 결과는 쓰지 않는다.
출력 selection.json: {status: waiting|none_pass|selected, arms: {...}, selected, rank}"""
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy")); sys.path.insert(0, os.path.join(ROOT, "tools/teacher_spatial_improve"))
TSI = os.path.join(ROOT, "results/teacher_spatial_improve_20261202")
RD = os.path.join(ROOT, "results/teacher_staged_rollout_20261202")
GEN = dict(geo=f"{TSI}/arm_geo/gen_eval_1F_real.jsonl", grpo=f"{TSI}/arm_grpo/gen_eval_1F.jsonl", prec=f"{TSI}/arm_grpo_prec/gen_eval_4F_E1000.jsonl")
DONE_MARK = dict(geo=(f"{TSI}/arm_geo/run.log", "E 생성 끝"), grpo=(f"{TSI}/arm_grpo/run.log", "E 생성 끝"),
                 prec=(f"{TSI}/arm_grpo_prec/run.log", "E1000 생성 끝"))
DEADLINE = "2026-12-06 12:00"   # 이 시각까지 판정이 안 난 군은 '미판정 — 제외'(사전 등록 §3.2)


def gen_done(arm):
    p, s = DONE_MARK[arm]
    return os.path.exists(p) and s in open(p).read()


def verdict(arm):
    """반환 (상태, PASS 또는 None, 판정 파일)."""
    if arm in ("geo", "grpo"):
        cands = [f"{TSI}/judge_tsi.json", f"{RD}/judge/judge_tsi.json"]
        for p in cands:
            if os.path.exists(p):
                j = json.load(open(p))
                if j.get("arms", {}).get(arm) not in (None, "missing") and arm in j.get("arm_verdict", {}):
                    return "judged", bool(j["arm_verdict"][arm]["PASS"]), p
    else:
        for p in (f"{TSI}/judge_prec.json", f"{RD}/judge/judge_prec.json"):
            if os.path.exists(p):
                j = json.load(open(p))
                if "verdict" in j:
                    return "judged", bool(j["verdict"]["PASS"]), p
    return ("gen_done" if gen_done(arm) else "pending"), None, None


def e1000_metric(arm):
    import tga_common as G
    import eval_mf as EM
    import judge_prec as JP
    infos = G.load_infos(); by = {i["token"]: i for i in infos}; chain = G.prev_chain(infos)
    toks = JP.e1000(); ts = set(toks)
    te, _ = EM.load_gen(GEN[arm], ts, chain)
    rep = JP.report(JP.pos_rows(te["direct"], toks, by))
    rt, rg = G.evaluate(te["direct"], toks, by, G.label8(toks), G.scene_conditions())
    return dict(pos_report=rep, summary=dict(recall_all2=float(sum(r["ok2"] for r in rg) / max(len(rg), 1)),
                                             prec2=float(sum(r["m2"] for r in rt) / max(len(rt), 1)), n_gt=len(rg), n_teacher=len(rt)))


def pos_mean(rep):
    return float(rep["pos_mean"])


def recall_all(s):
    return float(s["recall_all2"])


def main(force_deadline=False):
    arms = {}
    for a in ("geo", "grpo", "prec"):
        st, ok, p = verdict(a); arms[a] = dict(state=st, PASS=ok, judge_file=p)
    past = time.strftime("%Y-%m-%d %H:%M") >= DEADLINE or force_deadline
    unresolved = [a for a, v in arms.items() if v["state"] != "judged"]
    out = dict(time=time.strftime("%F %T"), deadline=DEADLINE, arms=arms)
    passed = [a for a, v in arms.items() if v["PASS"]]
    if unresolved and not past:
        out.update(status="waiting", passed_so_far=passed, unresolved=unresolved)
    elif not passed:
        out.update(status="none_pass", excluded_unjudged=unresolved)
    else:
        m = {a: e1000_metric(a) for a in passed}
        key = {a: (pos_mean(m[a]["pos_report"]), -recall_all(m[a]["summary"]), ["geo", "grpo", "prec"].index(a)) for a in passed}
        rank = sorted(passed, key=lambda a: key[a])
        if len(rank) > 1 and abs(key[rank[0]][0] - key[rank[1]][0]) < 0.01:   # 동률 → 재현율 → 비용
            rank = sorted(passed, key=lambda a: (round(key[a][0], 2), key[a][1], key[a][2]))
        out.update(status="selected", selected=rank[0], rank=rank, e1000=m, excluded_unjudged=unresolved)
    json.dump(out, open(os.path.join(RD, "selection.json"), "w"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "e1000"}, default=float, ensure_ascii=False))


if __name__ == "__main__":
    main(force_deadline="--deadline_now" in sys.argv)
