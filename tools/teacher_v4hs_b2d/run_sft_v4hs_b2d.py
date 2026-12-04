# 수정(2026-12-04): 센서 감독 교사 v4HS B2D 판 SFT 진입점 — tools/teacher_v4hs/run_sft_v4hs.py 사본. nuScenes v4HS 학습 루프·손실(train_sft_v4hs.py,
#   sft_v4hs.py, head_v4hs.py)을 무수정 import 하고, B2D 에서 다른 것만 런타임 치환한다(이 프로세스 안에서만):
#   (1) 자료 = data/vla_teacher/v4h_b2d(teacher_gt_b2d_{train,val}.jsonl, 6 캠 × [t−1.0 s, t] = 12 장, 1600×900 → 448×896 bicubic — nuScenes v4 와 같은 형식),
#       분할 = data/vla_teacher/b2d/fold_split_b2d_kf2hz.json(v2 B2D 교사와 같은 2-fold·hold-out),
#   (2) 머리 정답 = data/vla_teacher/v4h_b2d/head_gt_{split}.pkl, 머리 출력 클래스 9(B2D 검출 클래스), 영상 경로 rgb_* → CAM_* 순서 검사,
#   (3) 센서 정답 = data/vla_teacher/v4hs_b2d(sensor_targets_v4hs_b2d.py 산출, nuScenes 판과 같은 파일 이름·형식),
#   (4) 따뜻한 시작 = 같은 fold 의 v2 B2D 병합 교사(results/vla_teacher/b2d/b2d_merged_fold{A,B}_qa) — 특수 토큰 = v4h_b2d/special_tokens.txt.
"""사용(GPU 배정 뒤): python tools/teacher_v4hs_b2d/run_sft_v4hs_b2d.py --fold A --base results/vla_teacher/b2d/b2d_merged_foldA_qa \
   --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 --system data --prev on --out <dir> [train_sft 인자]
CPU 점검: CUDA_VISIBLE_DEVICES="" python tools/teacher_v4hs_b2d/run_sft_v4hs_b2d.py --dry_run ..."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ["V4HS_TGT_DIR"] = os.path.join(ROOT, "data/vla_teacher/v4hs_b2d")   # sft_v4hs import 전에(그 모듈이 import 때 읽는다)
os.environ.setdefault("V4HS_TGT_SFX", "")
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs"):
    sys.path.insert(0, os.path.join(ROOT, p))
import sft_common as S  # noqa: E402
import sft_v3 as S3  # noqa: E402
import sft_v4 as SV  # noqa: E402
import head_v4h as H  # noqa: E402
import sft_v4h as SH4  # noqa: E402
import sft_v4hs as SH  # noqa: E402
import train_sft_v4hs as TS  # noqa: E402

B2D_DIR = os.path.join(ROOT, "data/vla_teacher/v4h_b2d")
B2D_FOLD_FILE = os.path.join(ROOT, "data/vla_teacher/b2d/fold_split_b2d_kf2hz.json")
B2D_CLASSES = ["car", "van", "truck", "bicycle", "traffic_sign", "traffic_cone", "traffic_light", "pedestrian", "others"]
CAM_DIR = {"rgb_front": "CAM_FRONT", "rgb_front_left": "CAM_FRONT_LEFT", "rgb_front_right": "CAM_FRONT_RIGHT",
           "rgb_back_left": "CAM_BACK_LEFT", "rgb_back": "CAM_BACK", "rgb_back_right": "CAM_BACK_RIGHT"}
_ORIG_HEAD = H.RegHead3D


class RegHead3DB2D(_ORIG_HEAD):
    """head_v4h.RegHead3D 그대로(쿼리 300, d 256, 6 층, 6 캠), 출력 클래스만 B2D 9."""
    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=len(B2D_CLASSES), seed=0):
        super().__init__(d_in=d_in, d=d, nh=nh, ff=ff, n_layers=n_layers, n_q=n_q, n_cls=n_cls, seed=seed)


def rays_for_b2d(rec, g):
    names = [CAM_DIR.get(os.path.basename(os.path.dirname(p))) for p in rec["cams"]]
    if names != H.CAM_ORDER:
        raise ValueError(f"{rec['token']}: 현재 프레임 카메라 순서 {names} != {H.CAM_ORDER}")
    return H.cam_rays(g["calib"])


def b2d_tokens():
    return [l.strip() for l in open(os.path.join(B2D_DIR, "special_tokens.txt")) if l.strip()]


def base_chain_info_b2d(base, fold, fold_file=B2D_FOLD_FILE):
    """sft_v3.base_chain_info_v3 와 같은 규칙(병합 v2 교사만, 같은 fold·분할 해시), 특수 토큰 비교만 B2D 목록."""
    from pathlib import Path
    tm = Path(base) / "teacher_meta.json"
    if not tm.exists():
        raise SystemExit(f"[거부] {tm} 없음 — v4HS B2D 의 base 는 v2 B2D 병합 교사")
    m = json.load(open(tm))
    if not m.get("merged_from"):
        raise SystemExit(f"[거부] {tm}: 병합 교사가 아니다(merged_from 없음)")
    fi = m.get("fold") or {}
    d, _ = S.load_fold_split(fold_file)
    if fi.get("fold") != fold or fi.get("fold_sha256") != d["sha256"]:
        raise SystemExit(f"[거부] v2 B2D 교사 fold={fi.get('fold')}·분할 해시가 이번 fold {fold}·B2D 분할과 다르다")
    if m.get("special_tokens") != b2d_tokens():
        raise SystemExit("[거부] v2 B2D 교사 특수 토큰 목록이 v4h_b2d/special_tokens.txt 와 다르다")
    return dict(kind="v2_teacher_merged_b2d", path=S._realpath(base), teacher_meta_sha256=S.file_sha256(tm), fold=fold,
                fold_sha256=d["sha256"], v2_base_chain=m.get("base_chain"), v2_merged_from=m.get("merged_from"))


def install():
    S3.install_chain()
    S.base_chain_info = base_chain_info_b2d
    TS.base_chain_info = base_chain_info_b2d
    TS.add_special_tokens = S3.add_special_tokens_v3
    TS.init_new_rows = S3.init_new_rows_v3
    TS.TeacherSFTDataset = SH.V4HSDataset
    SH4.GT_DIR = B2D_DIR
    SH4.rays_for = rays_for_b2d
    H.RegHead3D = RegHead3DB2D

    def resolve_b2d(args):
        if args.navsim_sft_dir is not None:
            raise SystemExit("v4HS B2D 는 --navsim_sft_dir 금지")
        if args.data_dir is None:
            args.data_dir = B2D_DIR
        if os.path.realpath(args.data_dir) != os.path.realpath(B2D_DIR):
            raise SystemExit(f"v4HS B2D 자료는 {B2D_DIR} 고정")
        if args.fold not in ("A", "B"):
            raise SystemExit("--fold A|B 필요")
        if args.fold_file == TS.FOLD_FILE:
            args.fold_file = B2D_FOLD_FILE
        if os.path.realpath(args.fold_file) != os.path.realpath(B2D_FOLD_FILE):
            raise SystemExit(f"B2D 분할 파일은 {B2D_FOLD_FILE} 고정")
        if args.pixels not in (None, SV.PIXELS) or args.num_cams not in (None, SV.CAM_N):
            raise SystemExit(f"v4HS B2D 는 pixels={SV.PIXELS}·6 캠 고정")
        args.num_cams, args.pixels = SV.CAM_N, SV.PIXELS
    TS.resolve_navsim_args = resolve_b2d


if __name__ == "__main__":
    install()
    TS.main()
