# 신규(2026-12-03 22시대): check_ready.py 사본 — 추론 경량화 A 캐시(context + reghead, 색인 constrained_decoding none_prefix_only_A·cache_option inference_light_A) 규칙. 통합 C2 최종 v4H 판 1 단계 기동 조건 검사(CPU, 읽기만) — docs/c2_final_v4h_prereg_20261203.md §3.
#   종료 코드: 0 = 준비됨(V4H_PASS ∧ 두 fold 캐시 완결), 1 = 아직(판정 전·캐시 미완), 2 = v4H 불통과(아무것도 시작하지 않음), 3 = 캐시 이상(멈춤).
#   V4H_PASS = G1(results/teacher_v4_20261203/judge_v4H_full_val.json 의 verdict.PASS) ∧ G2(results/teacher_v4h_20261203/judge_v4H_full_val.json 의
#   verdict_head.PASS) — docs/teacher_reghead_prereg_20261203.md §4 그대로. 캐시 완결 = fold 교사 A·B 각각: 배정(기존 laq_cache 색인과 같은 2-fold
#   배정, 34,149 = train 28,130 + val 6,019) 표본이 새 색인에 모두 있고 layout_ok, 7 폴더 .pt 가 모두 있고, 7 폴더 _meta.json 에 그 교사의 finished 기록.
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G1 = os.path.join(ROOT, "results/teacher_v4_20261203/judge_v4H_full_val.json")
G2 = os.path.join(ROOT, "results/teacher_v4h_20261203/judge_v4H_full_val.json")
OLD = os.path.join(ROOT, "data/nuscenes/laq_cache")
NEW = os.path.join(ROOT, "data/nuscenes/laq_cache_v4h")
FOLDERS = ["context", "reghead"]   # 수정(2026-12-03): 추론 경량화 A


def idx(p):
    out = {}
    if os.path.exists(p):
        for ln in open(p):
            if ln.strip():
                e = json.loads(ln); out[e["token"]] = e
    return out


def main():
    msg = []
    if not (os.path.exists(G1) and os.path.exists(G2)):
        print("WAIT 판정 파일 없음"); return 1
    v1 = json.load(open(G1))["verdict"]; v2 = json.load(open(G2))["verdict_head"]
    p1, p2 = bool(v1["PASS"]), bool(v2["PASS"])
    msg.append(f"G1 PASS={p1} {v1.get('improved')} | G2 PASS={p2} {v2.get('improved')}")
    if not (p1 and p2):
        print("FAIL v4H 불통과 —", *msg); return 2
    for T in ("A", "B"):
        want = idx(os.path.join(OLD, "_index", f"teacher_{T}.jsonl"))
        have = idx(os.path.join(NEW, "_index", f"teacher_{T}.jsonl"))
        miss = [t for t in want if t not in have]
        if miss:
            print(f"WAIT teacher_{T} 색인 {len(want) - len(miss)}/{len(want)}", *msg); return 1
        bad = [t for t in want if not have[t].get("layout_ok", False) or have[t].get("constrained_decoding") != "none_prefix_only_A"
               or have[t].get("cache_option") != "inference_light_A"]   # 수정(2026-12-03): 추론 경량화 A 색인 규칙
        if bad:
            print(f"BAD teacher_{T} layout_ok 거짓 {len(bad)}", *msg); return 3
        for k in FOLDERS:
            m = json.load(open(os.path.join(NEW, "context", "_meta.json")))   # 수정(2026-12-03): 교사 요약은 context _meta(dict) 기준(reghead _meta 는 문자열 값)
            if not (isinstance(m.get("teachers"), dict) and m["teachers"].get(T, {}).get("finished")):
                print(f"WAIT {k}/_meta.json teacher_{T} finished 없음", *msg); return 1
            nf = [t for t in want if not os.path.exists(os.path.join(NEW, k, t + ".pt"))]
            if nf:
                print(f"BAD {k} 에 teacher_{T} .pt {len(nf)} 개 없음(색인은 완료)", *msg); return 3
        msg.append(f"teacher_{T} {len(want)} 완결")
    print("READY", *msg); return 0


if __name__ == "__main__":
    sys.exit(main())
