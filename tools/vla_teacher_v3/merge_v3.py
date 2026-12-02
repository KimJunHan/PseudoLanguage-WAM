# 수정(2026-12-01): 교사 재생성 v3 — LoRA 병합(v2 merge_teacher_lora.merge 그대로, 따뜻한 시작 base 의 기존 특수토큰만 허용).
#   python tools/vla_teacher_v3/merge_v3.py --adapter results/vla_teacher_v3/sft_foldA/final --out results/vla_teacher_v3/merged_foldA
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import sft_v3 as SV  # noqa: E402
import merge_teacher_lora as MG  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    a = ap.parse_args()
    MG.add_special_tokens = SV.add_special_tokens_v3      # 따뜻한 시작 base 는 토큰이 이미 있다(같은 목록·연속 id 검사)
    MG.merge(a.adapter, a.out, a.dtype, "cpu")
