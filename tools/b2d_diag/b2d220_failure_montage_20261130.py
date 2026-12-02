# 수정(2026-11-30): 새 파일 — 실패 경로의 최장 정지 구간 앞카메라+BEV 타일 모음(육안 분류용). CPU 전용.
import json, glob, os, sys, cv2, numpy as np
ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/b2d_220_failure_diag_20261130/montage"
def tiles(fold, frac):
    base = f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_fold{fold}/b2d220/save"
    R = json.load(open(f"{ROOT}/results/b2d_220_failure_diag_20261130/per_route_{fold}.json"))
    out = []
    for r in sorted([r for r in R if r["status"] != "Completed"], key=lambda r: (r["scen_type"], r["route"])):
        st = r["stalls"][0]
        step = int((st["t0"] + frac * st["dur"]) * 20) // 2 * 2
        imgs = sorted(glob.glob(f"{base}/{r['save']}/images/*.jpg"))
        cand = min(imgs, key=lambda p: abs(int(os.path.basename(p)[:-4]) - step))
        im = cv2.imread(cand)
        front = im[0:270, 480:960]; bev = cv2.resize(im[:, 1440:1980], (270, 270))
        t = np.concatenate([front, bev], 1)
        cv2.putText(t, f"{fold} {r['route']} {r['scen_type'][:24]} t{int(os.path.basename(cand)[:-4])/20:.0f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        out.append(t)
    return out
for fold in sys.argv[1:]:
    for frac in (0.1, 0.6):
        T = tiles(fold, frac)
        for k in range(0, len(T), 8):
            g = T[k:k + 8]
            while len(g) % 2: g.append(np.zeros_like(g[0]))
            rows = [np.concatenate(g[i:i + 2], 1) for i in range(0, len(g), 2)]
            cv2.imwrite(f"{OUT}/fold{fold}_f{int(frac*10)}_{k//8}.jpg", np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
