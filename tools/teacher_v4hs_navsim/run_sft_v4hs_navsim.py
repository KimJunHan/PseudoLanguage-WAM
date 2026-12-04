# 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM 판 SFT 진입점 — tools/teacher_v4h_navsim/run_sft_v4h_navsim.py 사본. 바뀐 곳 = 학습 루프 사본(train_sft_v4hs_navsim)·데이터셋(V4HSNavDataset)·sys.path.
#   사전 등록 docs/teacher_v4hs_navsim_prereg_20261204.md. 이하 원 머리말:
"""조리법 = nuScenes v4H 그대로(fp32·SDPA math, LoRA r16/α32 attn+mlp, lr 2e-4 cosine warmup 3 %, 1 에폭, micro 1 × 누적 16, seed 0,
CE + 0.1 × 머리 집합 손실(18 층), 머리 따로 clip 1.0, 마지막 체크포인트). NAVSIM 에서 다른 것은 자료뿐:
  * 자료 = data/vla_teacher/v4h_navsim/sft(fold{A,B}_{train,holdout}.jsonl). 분할 검사는 v2 NAVSIM SFT 자료에 원 검사
    (navsim_sft_common.navsim_fold_select: 분할 해시·로그 집합·교사 제외 로그·GT navtrain 해시)를 그대로 돌린 뒤,
    v4 파일이 그 행과 token·순서까지 같은지(+ v4 manifest 해시, 원본 manifest 해시) 확인하고 v4 행으로 바꾼다.
  * 영상 = 전방 3 캠 × [t−1.0 s, t], 448×896 직접 bicubic(pixels 401,408 = 512 토큰/장).
  * 따뜻한 시작 = 같은 fold 의 v2 NAVSIM 병합 교사(results/vla_teacher/navsim_merged_fold{A,B}_qa) — nuScenes v4H 가 v2 병합 교사
    (merged_fold{A,B}_qa)에서 시작한 것과 같은 규칙(fold·분할 해시·특수 토큰 검사, 학습된 토큰 행 그대로).
사용(GPU): python tools/teacher_v4h_navsim/run_sft_v4h_navsim.py --fold A --navsim_sft_dir data/vla_teacher/v4h_navsim/sft \
   --base results/vla_teacher/navsim_merged_foldA_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 --system data --prev on \
   --out <dir> [train_sft 인자]"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs", "tools/teacher_v4h_navsim"):  # 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v3 as S3  # noqa: E402
import sft_v4 as SV  # noqa: E402
import navsim_sft_common as NS  # noqa: E402
import navsim_teacher_common as N  # noqa: E402
import sft_v4h_navsim as SHN  # noqa: E402
import sft_v4hs_navsim as SSN  # noqa: E402  # 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM
import train_sft_v4hs_navsim as TS  # noqa: E402  # 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM #이전 train_sft_v4h_navsim

V2_SFT_DIR = NS.NAVSIM_SFT_DIR


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def base_chain_info_nav(base, fold, fold_file=NS.NAVSIM_FOLD_FILE):
    """v2 NAVSIM 병합 교사만 허용: merged_from 있음, 같은 fold·분할 해시, 특수 토큰 = NAVSIM v2 목록(코드북 K 반영)."""
    tm = Path(base) / "teacher_meta.json"
    if not tm.exists():
        raise SystemExit(f"[거부] {tm} 없음 — v4H NAVSIM 의 base 는 v2 NAVSIM 병합 교사")
    m = json.load(open(tm))
    if not m.get("merged_from"):
        raise SystemExit(f"[거부] {tm}: 병합 교사가 아니다(merged_from 없음)")
    fi = m.get("fold") or {}
    d, _ = S.load_fold_split(fold_file)
    if fi.get("fold") != fold or fi.get("fold_sha256") != d["sha256"]:
        raise SystemExit(f"[거부] v2 NAVSIM 교사 fold={fi.get('fold')}·분할 해시가 이번 fold {fold}·현재 NAVSIM 분할과 다르다")
    N.configure(NS.NAVSIM_CODEBOOK, NS.NAVSIM_THRESHOLDS)
    if m.get("special_tokens") != N.SPECIAL_TOKENS:
        raise SystemExit("[거부] v2 NAVSIM 교사 특수 토큰 목록이 NAVSIM 사전과 다르다")
    return dict(kind="v2_teacher_merged_navsim", path=S._realpath(base), teacher_meta_sha256=S.file_sha256(tm), fold=fold,
                fold_sha256=d["sha256"], v2_base_chain=m.get("base_chain"), v2_merged_from=m.get("merged_from"))


def resolve_nav(args):
    if args.navsim_sft_dir is None or args.fold not in ("A", "B") or args.data_dir is not None:
        raise SystemExit("v4H NAVSIM: --navsim_sft_dir(v4 NAVSIM 자료)·--fold A|B 필요, --data_dir 금지")
    if args.fold_file == TS.FOLD_FILE:
        args.fold_file = NS.NAVSIM_FOLD_FILE
    if args.pixels not in (None, SV.PIXELS) or args.num_cams not in (None, SHN.CAM_N):
        raise SystemExit(f"v4H NAVSIM 은 pixels={SV.PIXELS}·{SHN.CAM_N} 캠 고정")
    args.num_cams, args.pixels = SHN.CAM_N, SV.PIXELS


def navsim_select_v4(args):
    tr2, ho2, hold, hold_hash, fp, d, ninfo = NS.navsim_fold_select(V2_SFT_DIR, args.fold, args.fold_file)   # 원 검사 전부(v2 자료)
    vdir = Path(args.navsim_sft_dir) if os.path.isabs(args.navsim_sft_dir) else Path(ROOT) / args.navsim_sft_dir
    man = json.load(open(vdir / "manifest.json"))
    v2man, _ = NS.load_manifest(V2_SFT_DIR)
    if man.get("limit"):
        raise SystemExit(f"{vdir}: --limit 로 만든 부분 자료")
    if man["source_files"] != v2man["files"] or man["source_manifest_sha256"] != _sha(Path(V2_SFT_DIR) / "manifest.json"):
        raise SystemExit(f"{vdir}: v4 자료의 원본(v2 SFT 파일 해시)이 지금 v2 자료와 다르다")
    out = {}
    for part, ref in (("train", tr2), ("holdout", ho2)):
        name = f"fold{args.fold}_{part}"
        p = vdir / f"{name}.jsonl"
        sha = _sha(p)
        if sha != man["files"][name]:
            raise SystemExit(f"{p}: sha256 != v4 manifest")
        rs = NS.read_jsonl(p)
        if [r["token"] for r in rs] != [r["token"] for r in ref]:
            raise SystemExit(f"{p}: 행·순서가 v2 NAVSIM SFT 자료와 다르다")
        out[part] = rs
        ninfo.setdefault("v4", {})[part] = dict(path=str(p), sha256=sha, n=len(rs))
    ninfo["v4"]["manifest_sha256"] = _sha(vdir / "manifest.json")
    gt = SHN.head_gt()
    miss = [r["token"] for r in out["train"] + out["holdout"] if r["token"] not in gt]
    if miss:
        raise SystemExit(f"머리 정답 없는 표본 {len(miss)} (예 {miss[:3]})")
    ninfo["v4"]["head_gt"] = dict(path=SHN.GT_PATH, sha256=_sha(SHN.GT_PATH))
    e = d["train"][args.fold]
    finfo = dict(fold=args.fold, fold_file=fp, fold_sha256=d["sha256"], fold_scenes=e["n_scenes"],
                 fold_samples=e["n_samples"], generate=d["assignment"][f"teacher_{args.fold}"]["generate"], navsim_sft=ninfo)
    return out["train"], out["holdout"], hold, hold_hash, fp, finfo


def check_base_nav(args, base_chain):
    if base_chain["kind"] != "v2_teacher_merged_navsim":
        raise SystemExit("[거부] v4H NAVSIM 의 --base 는 v2 NAVSIM 병합 교사")


def install():
    S.base_chain_info = base_chain_info_nav            # 병합·캐시 단계의 verify_teacher_chain 도 같은 규칙
    TS.base_chain_info = base_chain_info_nav
    TS.add_special_tokens = S3.add_special_tokens_v3
    TS.init_new_rows = S3.init_new_rows_v3
    TS.TeacherSFTDataset = SSN.V4HSNavDataset  # 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM #이전 SHN.V4HNavDataset
    TS.resolve_navsim_args = resolve_nav
    TS.navsim_select = navsim_select_v4
    TS.check_navsim_base = check_base_nav


if __name__ == "__main__":
    install()
    TS.main()
