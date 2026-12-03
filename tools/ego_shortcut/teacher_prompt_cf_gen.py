# 수정(2026-12-03): NAVSIM·B2D 교사 프롬프트 자차 속도 반사실 캐시 생성(진단 전용 새 파일, 원 추출기·학습 코드 무변경).
#   원 추출기(tools/vla_teacher/extract_teacher_cache_{navsim,b2d}.py)의 run() 을 그대로 쓰고, 배정 함수만 감싸
#   (1) 지정 token 목록만 남기고 (2) 자차 상태 줄의 속도를 고정값으로(또는 교사 SFT 결측 문장으로) 바꾼다. 종가속·요레이트는 원값.
#   출력은 조건별 별도 루트(학습 캐시와 분리). 학생 쪽은 tools/ego_shortcut/teacher_prompt_cf_student.py 가 이 루트를 읽는다.
# 사용: CUDA_VISIBLE_DEVICES=3 python tools/ego_shortcut/teacher_prompt_cf_gen.py --dataset navsim --teacher A --model <병합 교사> \
#        --tokens <token 목록 txt> --speed 6 --out_root <.../navsim_cf/v6>     (--speed unavailable = 결측 문장)
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vla_teacher"))

SPEED_RE = re.compile(r"speed \d\d\.\d m/s")


def rewrite(r, speed, dropped_text):
    pp = dict(r["prompt_parts"])
    old = pp["ego"]
    if speed == "unavailable":
        new = pp.get("ego_dropped") or dropped_text
    else:
        if len(SPEED_RE.findall(old)) != 1:
            raise SystemExit(f"[거부] {r['token']}: 자차 줄에서 속도 표기를 정확히 1 번 찾지 못했다: {old!r}")
        new = SPEED_RE.sub(f"speed {float(speed):04.1f} m/s", old)
    u = r["prompt"]["user"]
    if u.split("\n").count(old) != 1:
        raise SystemExit(f"[거부] {r['token']}: user 문장에서 자차 줄을 정확히 1 번 찾지 못했다")
    pp["ego"] = new
    return dict(r, prompt_parts=pp, prompt=dict(r["prompt"], user="\n".join(new if x == old else x for x in u.split("\n"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["navsim", "b2d"], required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--speed", required=True, help="m/s 숫자 | unavailable | true(바꾸지 않음 = 재생성 기준)")
    a, rest = ap.parse_known_args()
    toks = [l.strip() for l in open(a.tokens) if l.strip()]
    want = set(toks)
    if a.dataset == "navsim":
        import extract_teacher_cache_navsim as M
        import common_v2 as CV
        orig = M.scan_assignment

        def patched(*args, **kw):
            assign, items, d, fp, stats = orig(*args, **kw)
            items = [(p, r if a.speed == "true" else rewrite(r, a.speed, CV.EGO_DROPPED)) for p, r in items if r["token"] in want]
            print(f"[cf] {a.dataset} speed={a.speed} 표본 {len(items)} / 요청 {len(want)}", flush=True)
            return assign, items, d, fp, stats
        M.scan_assignment = patched
    else:
        import extract_teacher_cache_b2d as M
        import common_b2d as CB
        orig = M.assigned

        def patched(*args, **kw):
            items, d, fp = orig(*args, **kw)
            items = [(p, r if a.speed == "true" else rewrite(r, a.speed, CB.EGO_DROPPED)) for p, r in items if r["token"] in want]
            print(f"[cf] {a.dataset} speed={a.speed} 표본 {len(items)} / 요청 {len(want)}", flush=True)
            return items, d, fp
        M.assigned = patched
    sys.argv = [M.__file__] + rest
    M.main()


if __name__ == "__main__":
    main()
