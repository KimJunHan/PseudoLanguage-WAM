#!/bin/bash
# 수정(2026-11-19): 새 파일 — Hugging Face 번들(SelfDriving-VLA/laq-ad-orin) 폴더를 만든다. 서버(x86_64)에서 실행.
#   내용: orin/(Dockerfile·스크립트·파라미터) src/laq_ad_src.tar.gz(소스 스냅숏) third_party/mmcv-1.7.1-torch27.tar.gz
#         checkpoints/<ckpt> data/kmeans/*.npy README.md bootstrap_orin.sh MANIFEST.json SHA256SUMS
#   인자: [체크포인트 경로] [출력 폴더]. 기본 = 현재 B2D 2단계 EMA(iter_176064), results/orin_bundle_<날짜>/
set -euo pipefail
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
CKPT=${1:-$R/results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth}
OUT=${2:-$R/results/orin_bundle_$(date +%Y%m%d)}
MMCV_SRC=/home1/irteam/data-vol1/src/mmcv_src
CFG=configs/b2d/v2_teacher/stage2/test_e3_nuim.py
mkdir -p "$OUT"/{orin,src,third_party,checkpoints,data/kmeans}
cp "$R"/tools/orin/{Dockerfile,entrypoint.sh,build_image.sh,run_container.sh,requirements_orin.txt,orin_student.yaml,sonata_calibration.yaml} "$OUT/orin/"
cp "$R"/tools/orin/bootstrap_orin.sh "$OUT/"; cp "$R"/tools/orin/BUNDLE_README.md "$OUT/README.md"
# ---- source snapshot (code only; x86 binaries, caches, large data excluded) ----
cd "$R"
find mmdet3d_plugin models configs tools bench2drive/leaderboard/team_code ros2/hipad_ros2_ws/src -type f -size +3M 2>/dev/null > "$OUT/src/excluded_large_files.txt" || true
tar -czf "$OUT/src/laq_ad_src.tar.gz" \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*.so' --exclude='*.egg-info' --exclude='*/build' --exclude='.pytest_cache' \
    --exclude='tools/latency' --exclude='*.pth' --exclude='*.pkl' --exclude='*.log' --exclude='*.jsonl' --exclude='*.bak*' \
    --exclude-from="$OUT/src/excluded_large_files.txt" \
    mmdet3d_plugin models projects configs tools bench2drive/leaderboard/team_code ros2/hipad_ros2_ws/src
# ---- mmcv 1.7.1 source with the local torch-2.7 patches (3 files) ----
( cd "$(dirname "$MMCV_SRC")" && tar -czf "$OUT/third_party/mmcv-1.7.1-torch27.tar.gz" --exclude='.git' --exclude='build' --exclude='*.so' --exclude='*.egg-info' --exclude='__pycache__' "$(basename "$MMCV_SRC")" )
( cd "$MMCV_SRC" && git diff > "$OUT/third_party/mmcv-1.7.1-torch27.patch" )
# ---- checkpoint + anchors ----
CK_NAME=b2d_stage2_e3_nuim_$(basename "$CKPT")
cp "$CKPT" "$OUT/checkpoints/$CK_NAME"
for f in data/kmeans/b2d_det_900.npy data/kmeans/b2d_map_100.npy data/kmeans/b2d_motion_6.npy data/kmeans/b2d_plan_spat_6x8_2m.npy data/kmeans/b2d_plan_spat_6x8_5m.npy; do cp -L "$f" "$OUT/data/kmeans/"; done
# ---- manifest + checksums ----
python - "$OUT" "$CK_NAME" "$CKPT" "$CFG" <<'PY'
import hashlib, json, os, subprocess, sys, datetime
out, ck_name, ck_src, cfg = sys.argv[1:5]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
m = dict(generated=datetime.datetime.now().isoformat(timespec="seconds"), host="h200-cloud",
         checkpoint=dict(path=f"checkpoints/{ck_name}", source=os.path.relpath(ck_src, "/home1/irteam/data-vol1/src/HiP-AD_refactor"), config=cfg,
                         note="B2D stage2 (teacher-fusion, E2 ego input) EMA, iter 176064. To be replaced by the final MCMC-SFT -> GRPO checkpoint when it finishes.",
                         teacher_mode_on_orin="none (eval_gate_scale 0 + dummy tokens)", sha256=sha(os.path.join(out, "checkpoints", ck_name))),
         env=dict(python="3.10", torch_server="2.7.1+cu128", mmcv="1.7.1 (source, torch-2.7 patches)", mmdet="2.28.2", flash_attn_server="2.8.3",
                  orin=dict(base_image="nvcr.io/nvidia/l4t-jetpack:r36.4.0", torch_index="https://pypi.jetson-ai-lab.io/jp6/cu126", torch="2.7.0", torchvision="0.22.0",
                            numpy="1.26.4", attn_impl="sdpa (HIPAD_ATTN_IMPL)", cuda_arch="8.7")),
         ros2=dict(distro="humble", packages=["hipad_msgs", "hipad_ros2"], launch="ros2 launch hipad_ros2 student_b2d.launch.py"),
         kmeans=sorted(os.listdir(os.path.join(out, "data", "kmeans"))))
json.dump(m, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1, ensure_ascii=False)
lines = []
for root, _, files in os.walk(out):
    for fn in sorted(files):
        p = os.path.join(root, fn); rel = os.path.relpath(p, out)
        if rel == "SHA256SUMS": continue
        lines.append(f"{sha(p)}  {rel}")
open(os.path.join(out, "SHA256SUMS"), "w").write("\n".join(sorted(lines, key=lambda s: s.split('  ',1)[1])) + "\n")
print("bundle:", out); print(open(os.path.join(out, "SHA256SUMS")).read())
PY
du -sh "$OUT"/* "$OUT"
