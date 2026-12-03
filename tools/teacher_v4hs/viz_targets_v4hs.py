# 수정(2026-12-03): 센서 감독 교사 v4HS — 새 파일(CPU). 정답 육안 점검: 6 캠(448×896, 교사 입력과 같은 직접 bicubic resize) 위에
#   토큰 중앙값 깊이(LiDAR = 실선 칸, DA = 점선 칸), 레이더 시선 속도 토큰(색 테두리), LiDAR 점 투영을 겹쳐 PNG 로 저장.
"""사용: python tools/teacher_v4hs/viz_targets_v4hs.py --rows 0 5000 20000 [--sfx ""] [--out results/teacher_v4hs_20261203/viz]"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4hs"))
import sensor_targets_v4hs as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[0])
    ap.add_argument("--sfx", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/teacher_v4hs_20261203/viz"))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(M.OUT, f"targets_train{a.sfx}.json")))
    mm = {k: np.load(os.path.join(M.OUT, f"tok_train_{k}{a.sfx}.npy"), mmap_mode="r") for k in ("dmed", "src", "vr")}
    infos = {i["token"]: i for i in pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]}  # 자체 생성(신뢰)
    sx, sy = 896 / M.SRC_W, 448 / M.SRC_H
    for r in a.rows:
        tok = meta["tokens"][r]; info = infos[tok]
        dmed = mm["dmed"][r].astype(np.float32); src = mm["src"][r]; vr = mm["vr"][r].astype(np.float32)
        _, pts = M.load_lidar(info, 0)
        fig, axs = plt.subplots(2, 3, figsize=(27, 9.5))
        for ci, cam in enumerate(M.CAMS):
            ax = axs.flat[ci]
            im = Image.open(os.path.join(ROOT, info["cams"][cam]["data_path"])).convert("RGB").resize((896, 448), Image.BICUBIC)
            ax.imshow(im); ax.set_title(f"{cam}  token median depth (solid LiDAR / dashed DA), radar v_r (red/blue)", fontsize=9)
            idx, u, v, z = M.project(info, cam, pts)
            ax.scatter(u * sx, v * sy, c=np.log(np.clip(z, 1, 60)), s=0.3, cmap="viridis", vmin=0, vmax=np.log(60))
            sl = slice(ci * 512, (ci + 1) * 512)
            for k in range(512):
                row, col = divmod(k, 32)
                s_ = src[sl][k]
                if s_ in (1, 2) and row % 2 == 0 and col % 2 == 0:
                    ax.text(col * 28 + 14, row * 28 + 14, f"{dmed[sl][k]:.0f}", fontsize=6, ha="center", va="center",
                            color="white" if s_ == 1 else "yellow")
                if s_ == 2:
                    ax.add_patch(Rectangle((col * 28, row * 28), 28, 28, fill=False, ls=":", lw=0.3, ec="yellow"))
                if np.isfinite(vr[sl][k]):
                    c = "red" if vr[sl][k] > 0.5 else ("blue" if vr[sl][k] < -0.5 else "white")
                    ax.add_patch(Rectangle((col * 28, row * 28), 28, 28, fill=False, lw=1.0, ec=c))
            ax.set_xlim(0, 896); ax.set_ylim(448, 0); ax.axis("off")
        fig.suptitle(f"v4HS sensor targets row {r} token {tok}: white/yellow numbers = LiDAR/DA token median depth (m), "
                     f"red/blue/white box = radar v_r >0.5 / <-0.5 / static", fontsize=11)
        fig.tight_layout()
        p = os.path.join(a.out, f"targets_row{r}.png")
        fig.savefig(p, dpi=80); plt.close(fig)
        print(p, flush=True)


if __name__ == "__main__":
    main()
