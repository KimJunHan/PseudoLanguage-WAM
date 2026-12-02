# 수정(2026-12-02): 새 파일 — 단계 ① 결정(사전 등록 docs/teacher_staged_rollout_20261202.md §3.4). CPU, 판정 파일만 읽음.
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RD = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "results/teacher_staged_rollout_20261202")


def rd(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    # 수정(12-02 22시대, 사용자 "관문 수치 기준을 너무 높게 잡지는 말자"): 판정 = stage1_judge.py(중간 문턱). 원 도구 판정(screen_*.json)은 보고만.
    import subprocess
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_judge.py"), os.path.relpath(RD, ROOT)], check=True, cwd=ROOT)
    j = rd(os.path.join(RD, "stage1_judge.json"))
    r = {k: (None if j.get(k) is None else j[k]["PASS"]) for k in ("P3", "P3b", "L1")}
    orig = dict(P3=(rd(os.path.join(RD, "screens/screen_p3.json")) or {}).get("PASS"), P3b=(rd(os.path.join(RD, "screens/screen_p3b.json")) or {}).get("PASS"),
                L1=((rd(os.path.join(RD, "l1/screen.json")) or {}).get("gate", {}).get("T", {}) or {}).get("PASS"))
    done = all(v is not None for v in r.values())
    out = dict(time=time.strftime("%F %T"), screens=r, original_rule_report=orig, complete=done,
               STAGE1_PASS=bool(any(v for v in r.values())) if done else None,
               next="단계 ② NAVSIM(조정자 승인 뒤 기동)" if done and any(r.values()) else ("멈춤 — 단계 ② 안 함" if done else "대기"),
               prereg=rd(os.path.join(RD, "l1/prereg.json")))
    json.dump(out, open(os.path.join(RD, "stage1_decision.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
