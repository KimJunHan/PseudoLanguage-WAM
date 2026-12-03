# 신규(2026-12-04): check_ready_A.py 사본 — 추가 등록 C(교사 교체 v4H → v4HS, 사용자 결정 12-04). 바뀐 것: 캐시 루트 data/nuscenes/laq_cache_v4hs,
#   판정 = results/teacher_v4hs_20261203/V4HS_VERDICT.json 의 V4HS_PASS(G1 results/teacher_v4_20261203/judge_v4HS_full_val.json ∧ G2 results/teacher_v4hs_20261203/judge_v4HS_full_val.json,
#   표시 파일 V4HS_PASS / V4HS_FAIL), context _meta 의 teacher_version = v4HS·prompt_mode B 확인. 나머지 규칙(색인·폴더·finished)은 그대로.
# 신규(2026-12-03 22시대): check_ready.py 사본 — 추론 경량화 A 캐시(context + reghead, 색인 constrained_decoding none_prefix_only_A·cache_option inference_light_A) 규칙. 통합 C2 최종 v4H 판 1 단계 기동 조건 검사(CPU, 읽기만) — docs/c2_final_v4h_prereg_20261203.md §3.
#   종료 코드: 0 = 준비됨(V4H_PASS ∧ 두 fold 캐시 완결), 1 = 아직(판정 전·캐시 미완), 2 = v4H 불통과(아무것도 시작하지 않음), 3 = 캐시 이상(멈춤).
#   V4H_PASS = G1(results/teacher_v4_20261203/judge_v4H_full_val.json 의 verdict.PASS) ∧ G2(results/teacher_v4h_20261203/judge_v4H_full_val.json 의
#   verdict_head.PASS) — docs/teacher_reghead_prereg_20261203.md §4 그대로. 캐시 완결 = fold 교사 A·B 각각: 배정(기존 laq_cache 색인과 같은 2-fold
#   배정, 34,149 = train 28,130 + val 6,019) 표본이 새 색인에 모두 있고 layout_ok, 7 폴더 .pt 가 모두 있고, 7 폴더 _meta.json 에 그 교사의 finished 기록.
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VD = os.path.join(ROOT, "results/teacher_v4hs_20261203")   # 수정(2026-12-04): 교사 v4HS 판정
OLD = os.path.join(ROOT, "data/nuscenes/laq_cache")
NEW = os.path.join(ROOT, "data/nuscenes/laq_cache_v4hs")   # 수정(2026-12-04): 교사 v4HS 캐시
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
    # 수정(2026-12-04): v4HS 종합 판정(표시 파일 + V4HS_VERDICT.json 이 서로 맞아야 함)
    vj = os.path.join(VD, "V4HS_VERDICT.json"); pas, fail = os.path.exists(os.path.join(VD, "V4HS_PASS")), os.path.exists(os.path.join(VD, "V4HS_FAIL"))
    if not os.path.exists(vj) or not (pas or fail):
        print("WAIT 판정 파일 없음"); return 1
    v = json.load(open(vj)); ok = bool(v.get("V4HS_PASS"))
    msg.append(f"V4HS_PASS={ok} G1={v.get('G1_pass')} G2={v.get('G2_pass')}")
    if pas == fail or ok != pas:
        print("BAD 판정 표시 파일과 V4HS_VERDICT.json 불일치", *msg); return 3
    if not ok:
        print("FAIL v4HS 불통과 —", *msg); return 2
    mc = json.load(open(os.path.join(NEW, "context", "_meta.json"))) if os.path.exists(os.path.join(NEW, "context", "_meta.json")) else {}
    want_meta = dict(teacher_version="v4HS", prompt_mode="B", cache_option="inference_light_A", constrained_decoding="none_prefix_only_A")
    diff = {k: mc.get(k) for k, w in want_meta.items() if mc.get(k) != w}
    if mc and diff:
        print(f"BAD context _meta 불일치 {diff}", *msg); return 3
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
