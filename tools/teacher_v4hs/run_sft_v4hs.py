# 수정(2026-12-03): 센서 감독 교사 v4HS — run_sft_v4h.py 사본. 같은 런타임 치환을 사본 train_sft_v4hs 에 적용 + 데이터셋 = V4HSDataset.
"""사용(GPU): python tools/teacher_v4h/run_sft_v4h.py --fold A --data_dir data/vla_teacher/v4 --base results/vla_teacher/merged_foldA_qa \
   --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 1 --system data --prev on --out <dir> [train_sft 인자]
v4 와 다른 점은 머리(공동 손실)뿐 — 자료·조리법·따뜻한 시작·fold 규칙은 v4 그대로(docs/teacher_reghead_design_20261203.md)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_v3 as S3  # noqa: E402
import sft_v4 as SV  # noqa: E402
import sft_v4hs as SH  # noqa: E402  # 수정(2026-12-03): 센서 감독 교사 v4HS
import train_sft_v4hs as TS  # noqa: E402  # 수정(2026-12-03): 센서 감독 교사 v4HS


def install():
    S3.install_chain()
    TS.base_chain_info = S3.base_chain_info_v3
    TS.add_special_tokens = S3.add_special_tokens_v3
    TS.init_new_rows = S3.init_new_rows_v3
    TS.TeacherSFTDataset = SH.V4HSDataset  # 수정(2026-12-03): 센서 감독 교사 v4HS

    def resolve_v4(args):
        if args.navsim_sft_dir is not None:
            raise SystemExit("v4HS SFT 는 nuScenes 만")
        if args.pixels not in (None, SV.PIXELS) or args.num_cams not in (None, SV.CAM_N):
            raise SystemExit(f"v4H 는 pixels={SV.PIXELS}·6 캠 고정")
        args.num_cams, args.pixels = SV.CAM_N, SV.PIXELS
    TS.resolve_navsim_args = resolve_v4
    sub = os.environ.get("V4_TRAIN_SUBSET")
    if sub:
        import json
        keep = set(json.load(open(sub))["tokens"])
        orig = TS.select_train_holdout

        def select_sub(args, recs, nav_sel=None):
            tr, ho, *rest = orig(args, recs, nav_sel)
            tr2 = [r for r in tr if r["token"] in keep]
            if len(tr2) != len(keep):
                raise SystemExit(f"부분집합 {len(keep)} 중 학습 쪽 {len(tr2)}")
            return (tr2, ho, *rest)
        TS.select_train_holdout = select_sub


if __name__ == "__main__":
    install()
    TS.main()
