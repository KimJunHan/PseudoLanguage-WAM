# 수정(2026-11-20): 사용자 지시 "학생이 교사의 기하 정보를 보다 잘 학습할 수 있는 방안" — 신규 파일.
"""교사가 스스로 생성한 답(gen_text, 캐시 _index/teacher_{A,B}.jsonl, fold 밖 생성)을 엄격 파서(common_v2.parse_answer)로 풀어
객체 칸 8개의 기하(횡 x·종 y[m, 라이다 좌표 = 학생 앵커와 같은 축], 길이·폭, 진행 방위 8 구간, 속력, 1/2/3 s 누적 변위)와
지도 줄 수치를 표본별 고정 크기 배열로 저장한다. 학생은 은닉 상태만 보던 것을 이 숫자로 위치 부호화·제안 앵커에 쓴다.
GT 는 쓰지 않는다(교사 생성 텍스트만) — 추론 때도 같은 값이 있다.
출력: data/nuscenes/laq_cache/geom/teacher_geom.npz (tokens, obj (N,8,13) float32, obj_valid (N,8) bool, map (N,16) float32, map_valid (N,16) bool)
obj 열: x, y, length, width, cos(head), sin(head), speed, dx1, dy1, dx2, dy2, dx3, dy3 (방위 <na>(콘) → cos=sin=0)."""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common_v2 as C  # noqa: E402

ROOT = HERE.parents[2]
IDX = ROOT / "data/nuscenes/laq_cache/_index"
OUT = ROOT / "data/nuscenes/laq_cache/geom"
SEC = {"front": 0, "front-left": 1, "left": 2, "back-left": 3, "back": 4, "back-right": 5, "right": 6, "front-right": 7}


def head_vec(h):
    if h is None or h not in SEC:
        return 0.0, 0.0
    a = math.pi / 2 + SEC[h] * math.pi / 4      # 전방 = +y(종), 왼쪽 = −x 쪽으로 반시계
    return math.cos(a), math.sin(a)


def num(v):
    return (float(v), True) if isinstance(v, (int, float)) else (0.0, False)


def main():
    toks, obj, ov, mp, mv = [], [], [], [], []
    bad = 0
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(IDX / f):
            r = json.loads(line)
            p = C.parse_answer(r["gen_text"])       # 실패 시 예외(캐시 parse_ok 전부 True 여야 함)
            o = np.zeros((8, 13), np.float32); v = np.zeros(8, bool)
            for k, b in enumerate(p["objects"][:8]):
                c, s = head_vec(b.get("heading"))
                fut = b.get("fut") or [[0, 0]] * 3
                fut = [[(q if isinstance(q, (int, float)) else 0.0) for q in pt] for pt in fut]
                o[k] = [b["lat"], b["lon"], b["length"], b["width"], c, s, b.get("speed") or 0.0] + [q for pt in fut for q in pt]
                v[k] = True
            m = p["map"] or {}
            vals = []
            pc = m.get("ped_crossing")
            vals.append(num(pc["dist"] if pc else None))
            vals.append(num(m.get("n_divider"))); vals.append(num(m.get("n_boundary")))
            for d in ("0", "10", "20"):
                ln = (m.get("lanes") or {}).get(d) or {}
                for kk in ("div_l", "div_r", "bnd_l", "bnd_r"):
                    vals.append(num(ln.get(kk)))
            vals.append(num(m.get("free_dist")))
            if len(vals) != 16:
                raise RuntimeError(len(vals))
            toks.append(r["token"]); obj.append(o); ov.append(v)
            mp.append([a for a, _ in vals]); mv.append([b for _, b in vals])
    if len(set(toks)) != len(toks):
        raise RuntimeError("token 중복")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "teacher_geom.npz", tokens=np.array(toks, "U32"), obj=np.stack(obj), obj_valid=np.stack(ov),
             map=np.array(mp, np.float32), map_valid=np.array(mv, bool))
    print("표본", len(toks), "객체 칸 유효 평균", float(np.stack(ov).sum(1).mean()), "지도 값 유효 비율", float(np.array(mv).mean()), "bad", bad)


if __name__ == "__main__":
    main()
