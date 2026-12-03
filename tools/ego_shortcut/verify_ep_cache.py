# 수정(2026-12-03): EP 캐시 검증(새 파일). 실행 중인 추출기 파일(extract_teacher_cache_ep.py)을 고치지 않으려고 따로 둔다
#   (그 파일의 sha 가 캐시 _meta 의 script_sha256 에 기록돼 있다). 원 verify() 는 교사 배정 전체를 기대 집합으로 잡으므로,
#   배정 함수를 감싸 EP 표본 규칙(train part 이고 u_pick < ep_p)으로만 줄인 뒤 같은 verify() 를 그대로 부른다.
# 사용: CUDA_VISIBLE_DEVICES="" python tools/ego_shortcut/verify_ep_cache.py --verify --data_dir data/vla_teacher/v2 [--deep]
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_teacher_cache_ep as E  # noqa: E402

_orig = E.assigned_records
_P = dict(p=0.5, seed=20261203)
for i, x in enumerate(sys.argv):
    if x == "--ep_p":
        _P["p"] = float(sys.argv[i + 1])
    if x == "--ep_seed":
        _P["seed"] = int(sys.argv[i + 1])


def _ep_only(*args, **kw):
    items, d, fp = _orig(*args, **kw)
    keep = [(p, r) for p, r in items if p.startswith("train.") and E._u01(_P["seed"], r["token"], "pick") < _P["p"]]
    print(f"[verify-ep] 배정 {len(items)} → EP 기대 {len(keep)}", flush=True)
    return keep, d, fp


E.assigned_records = _ep_only
if __name__ == "__main__":
    E.main()
