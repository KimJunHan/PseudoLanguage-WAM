# 수정(2026-12-03): 센서 감독 교사 v4HS — finalize_cache_v4h_A.py 사본(검사 규칙 동일, 경로만). 아래는 원본 머리말.
# 수정(2026-12-03): v4H 캐시 선택 A(context + reghead) 용 — finalize_cache_v4h.py 사본(CPU). 분할 색인 → 교사별 색인 teacher_<T>.jsonl(학생 로더가 읽는 이름) 합치기 + 완전성 검사.
"""검사(하나라도 어긋나면 실패, 아무것도 고치거나 건너뛰지 않음):
  - 교사별 분할 색인 _index/teacher_<T>.shard<k>of<N>.jsonl 이 N 개 모두 있고, token 이 서로소이며 합 = 배정 표본 수(2-fold 배정과 정확히 같음).
  - 두 교사 합 = train + val 34,149, 교사 사이 중복 없음.
  - 모든 줄 layout_ok·constrained_decoding = none_prefix_only_A·cache_option = inference_light_A.
  - 2 폴더(context + reghead) 파일이 모두 있고, 폴더마다 첫 파일은 모양·dtype 전부 확인, 나머지는 같은 파일 크기(--deep 이면 전부 열어 모양·유한성).
통과하면 teacher_<T>.jsonl 을 원자적으로 쓰고(이미 있으면 내용이 같을 때만 통과, 다르면 실패) 각 폴더 _meta 의 교사 요약(n_done·finished)을 갱신한다.
사용: python tools/teacher_v4h/finalize_cache_v4h_A.py --root <laq_cache_v4h> --shards 8 [--deep]"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, HERE)
import extract_teacher_cache_v2 as X  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import sft_common as S  # noqa: E402
FOLDERS = ("context", "reghead")

V4_DIR = Path(ROOT) / "data/vla_teacher/v4"
TOTAL = 34149


def check(path, folder, L, D, deep):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=not deep)
    keys = {"hidden", "attn_mask"} | ({"decoded"} if folder == "reghead" else set())
    if set(d) != keys:
        return f"키 {sorted(d)}"
    if tuple(d["hidden"].shape) != (L, D) or d["hidden"].dtype != torch.bfloat16 or tuple(d["attn_mask"].shape) != (L,):
        return f"모양 {tuple(d['hidden'].shape)} {d['hidden'].dtype}"
    if folder == "reghead" and tuple(d["decoded"].shape) != (300, 23):
        return f"decoded {tuple(d['decoded'].shape)}"
    if deep and not all(bool(torch.isfinite(v.float()).all()) for v in d.values()):
        return "비유한"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--deep", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    allidx, problems = {}, []
    for T in ("A", "B"):
        items, _, _ = X.assigned_records(V4_DIR, S.FOLD_FILE, T)
        exp = [r["token"] for _, r in items]
        got = {}
        for k in range(a.shards):
            p = root / "_index" / f"teacher_{T}.shard{k}of{a.shards}.jsonl"
            if not p.exists():
                problems.append(f"{p.name} 없음"); continue
            for line in open(p):
                if not line.strip():
                    continue
                e = json.loads(line)
                if e["token"] in got:
                    problems.append(f"{T} 중복 {e['token']}")
                got[e["token"]] = line
        miss = [t for t in exp if t not in got]; extra = [t for t in got if t not in set(exp)]
        if miss or extra:
            problems.append(f"{T}: 누락 {len(miss)} 초과 {len(extra)} (배정 {len(exp)})")
        bad = [t for t, l in got.items() if not (json.loads(l)["layout_ok"] is True and json.loads(l)["constrained_decoding"] == "none_prefix_only_A"
                                                 and json.loads(l)["cache_option"] == "inference_light_A")]
        if bad:
            problems.append(f"{T}: layout/선택 A 표식 불량 {len(bad)}")
        for t in got:
            if t in allidx:
                problems.append(f"교사 사이 중복 {t}")
        allidx.update({t: (T, got[t]) for t in got})
        allidx[f"__order_{T}"] = (T, [t for t in exp if t in got])
    n = sum(1 for k in allidx if not k.startswith("__"))
    if n != TOTAL:
        problems.append(f"합 {n} != {TOTAL}")
    metas = {f: json.load(open(root / f / "_meta.json")) for f in FOLDERS}
    for f, m in metas.items():
        L, D = m["L"], m["hidden_dim"]; size0 = None
        for t in (k for k in allidx if not k.startswith("__")):
            p = root / f / f"{t}.pt"
            if not p.exists():
                problems.append(f"{f}/{t}.pt 없음"); continue
            if a.deep or size0 is None:
                msg = check(p, f, L, D, a.deep)
                if msg:
                    problems.append(f"{f}/{t}: {msg}")
                size0 = size0 or p.stat().st_size
            elif p.stat().st_size != size0:
                msg = check(p, f, L, D, False)
                if msg:
                    problems.append(f"{f}/{t}: {msg}")
    if problems:
        print("[finalize] FAIL", len(problems), problems[:10], flush=True)
        sys.exit(1)
    for T in ("A", "B"):
        out = root / "_index" / f"teacher_{T}.jsonl"
        text = "".join(allidx[t][1] if allidx[t][1].endswith("\n") else allidx[t][1] + "\n" for t in allidx[f"__order_{T}"][1])
        if out.exists():
            if out.read_text() != text:
                print(f"[finalize] FAIL {out} 이미 있고 내용이 다르다", flush=True); sys.exit(1)
        else:
            tmp = out.with_name(out.name + f".tmp{os.getpid()}")
            with open(tmp, "w") as fh:
                fh.write(text); fh.flush(); os.fsync(fh.fileno())
            os.replace(tmp, out)
        summ = dict(n_done=len(allidx[f"__order_{T}"][1]), n_layout_bad=0, shards=a.shards,
                    finished=datetime.datetime.now().isoformat(timespec="seconds"), finalized_by="finalize_cache_v4hs_A.py")
        for f, m in metas.items():
            X.update_meta(root / f, dict(folder=f, L=m["L"], hidden_dim=m["hidden_dim"], cache_option="inference_light_A"), T, {**m["teachers"][T], **summ})
    print(f"[finalize] OK — {TOTAL} 표본 × 2 폴더(context·reghead, 선택 A), 색인 teacher_A/B.jsonl (deep={a.deep})", flush=True)


if __name__ == "__main__":
    main()
