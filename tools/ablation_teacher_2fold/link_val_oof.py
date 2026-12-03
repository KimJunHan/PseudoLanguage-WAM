# 수정(2026-12-03): 새 파일 — ablation A2: in-fold 캐시 폴더에 val 표본을 배포 캐시(OOF, 학생 평가와 같은 것) 파일 심볼릭 링크로 넣는다.
"""data/nuscenes/laq_cache_infold_20261203/<폴더>/<val token>.pt → ../../laq_cache/<폴더>/<token>.pt,
색인 _index/teacher_valoof.jsonl = 배포 색인의 val 줄 그대로(교사 A=val.B, B=val.A). 이미 있으면 같은지 확인만. 끝에 train·val 개수 검사."""
import json
import os
import sys
from pathlib import Path

DEP = Path("/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache")
NEW = Path("/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_infold_20261203")
FOLDERS = ["context", "detection", "tracking", "motion", "map", "plan", "action"]


def main():
    rows = []
    for T in "AB":
        for line in open(DEP / "_index" / f"teacher_{T}.jsonl"):
            e = json.loads(line)
            if e["part"].startswith("val"):
                rows.append(line if line.endswith("\n") else line + "\n")
    if len(rows) != 6019:
        raise SystemExit(f"val 줄 {len(rows)} != 6019")
    n_link = 0
    for line in rows:
        t = json.loads(line)["token"]
        for f in FOLDERS:
            dst = NEW / f / f"{t}.pt"
            src = DEP / f / f"{t}.pt"
            if not src.exists():
                raise SystemExit(f"배포 캐시 파일 없음 {src}")
            if dst.is_symlink() or dst.exists():
                if os.path.realpath(dst) != os.path.realpath(src):
                    raise SystemExit(f"{dst} 가 다른 파일을 가리킨다")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src, dst); n_link += 1
    idx = NEW / "_index" / "teacher_valoof.jsonl"
    if idx.exists():
        if open(idx).read() != "".join(rows):
            raise SystemExit("기존 teacher_valoof.jsonl 이 배포 val 색인과 다르다")
    else:
        open(idx, "w").write("".join(rows))
    # 개수 검사: train in-fold(A=train.A 14,062, B=train.B 14,068) + val 6,019
    n = {}
    for T in "AB":
        n[T] = sum(1 for l in open(NEW / "_index" / f"teacher_{T}.jsonl") if l.strip())
    print(f"링크 새로 {n_link}, 색인 train A {n['A']} B {n['B']} val {len(rows)}")
    if (n["A"], n["B"]) != (14062, 14068):
        raise SystemExit("train in-fold 색인 개수가 분할 파일과 다르다")


if __name__ == "__main__":
    main()
