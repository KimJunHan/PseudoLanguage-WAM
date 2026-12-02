# 수정(2026-11-26): 통합 본 교사 캐시 — 생성 토큰별 18 층 은닉 → 물체 줄마다 평균(새 파일).
"""pool_lines(tok, ids, hid, fmt) → (pooled (N, D) float32, info).
- 생성 문자열을 토큰 조각으로 나눠 문자 구간을 만들고(조각 이어 붙임 = 전체 디코드여야 함 — 아니면 예외), '\\n' 으로 줄을 나눈다.
- 물체 줄 = W 줄 규칙(v1 줄 + v·a·w 접미사)으로 정확히 한 물체가 읽히는 줄. v2 의 첫 줄 n=K 와 형식이 틀린 줄은 토큰을 만들지 않고 센다.
- 줄 토큰 = 그 줄과 문자 구간이 겹치는 생성 토큰(줄바꿈만인 토큰 제외)의 은닉 평균. 상한 도달 행은 마지막 생성 토큰의 은닉이 없다 → 있는 토큰만 평균(info 에 기록).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_v2_common as V  # noqa: E402


def pool_lines(tok, ids, hid, fmt, D=1536):
    full = tok.decode(ids, skip_special_tokens=False)
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    if "".join(pieces) != full:   # 검토 2: 비 ASCII 등 — 앞부분 디코드 길이로 구간을 정한다(원인 제거, 근사 아님)
        ends = [len(tok.decode(ids[:k + 1], skip_special_tokens=False)) for k in range(len(ids))]
        if ends[-1] != len(full) or any(b < a for a, b in zip([0] + ends[:-1], ends)):
            raise ValueError(f"줄 구간을 정할 수 없다(앞부분 디코드 길이 비단조) ids[:20]={ids[:20]}")
        pieces = [full[s:e] for s, e in zip([0] + ends[:-1], ends)]
    if len(hid) not in (len(ids), len(ids) - 1):
        raise ValueError(f"은닉 개수 {len(hid)} vs 토큰 {len(ids)}")
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos); pos += len(p)
    out, n_bad, n_decl, cs = [], 0, None, 0
    lines = full.split("\n")
    for li, ln in enumerate(lines):
        ce = cs + len(ln)
        s = ln.strip()
        if s:
            if fmt == "v2" and li == 0 and V.P2.COUNT_RE.match(s):
                n_decl = int(V.P2.COUNT_RE.match(s).group(1))
            elif fmt == "v1" and li == 0 and s == "none":
                pass
            else:
                objs, bad = V.W.parse_answer(s)
                if bad or len(objs) != 1:
                    n_bad += 1
                else:
                    ks = [k for k in range(len(ids)) if k < len(hid) and starts[k] < ce and starts[k] + len(pieces[k]) > cs
                          and pieces[k].strip("\n") != ""]
                    if not ks:
                        raise ValueError(f"줄 {li} 에 은닉 있는 토큰이 없다")
                    out.append(torch.stack([hid[k] for k in ks]).mean(0))
        cs = ce + 1
    pooled = torch.stack(out) if out else torch.zeros(0, D)
    return pooled, dict(n_obj=len(out), n_bad=n_bad, n_declared=n_decl, n_tokens=len(ids), lost_last=len(hid) < len(ids))
