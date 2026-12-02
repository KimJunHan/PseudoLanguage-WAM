# 신규(2026-12-01): T3 — 에이전트 덤프 폴더별 학생 splat 점유 S (n,16,8) 저장 → results/teacher_splat_mf_20261201/student/<이름>.npz
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import splat_lib as SP  # noqa: E402

OUT = "results/teacher_splat_mf_20261201/student"
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for dd in sys.argv[1:]:
        t0 = time.time()
        tok, S = SP.student_dir(dd)
        np.savez(os.path.join(OUT, os.path.basename(dd.rstrip("/")) + ".npz"), tokens=tok, S=S)
        print(f"[student] {dd} {S.shape} 평균 {S.mean():.4f} {time.time() - t0:.0f}s", flush=True)
