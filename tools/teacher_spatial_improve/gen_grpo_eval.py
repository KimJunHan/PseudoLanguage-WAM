# 수정(2026-12-02): 새 파일 — GRPO 교사(원본 Qwen2-VL-2B + SFT 파일럿 LoRA 병합 + GRPO LoRA 병합) 탐욕 생성.
"""gen_wm_fast 와 같은 복호(decode_batch 그대로 import)·같은 출력 형식(token, cam, gen_text, n_new, hit_max, stop)·재개 규칙.
평가 행 = results/teacher_geom_accuracy_20261201/mf_data/eval_1F.jsonl(E 2,000 × 6 캠, train.B). val 미사용."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/teacher_geom_pilot", "tools/teacher_world_model/wm_pilot", "tools/vla_teacher", "tools/teacher_spatial_improve"):
    sys.path.insert(0, str(ROOT / p))
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import exact_fp32_attention  # noqa: E402
from gen_wm_fast import decode_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grpo_run", required=True)
    ap.add_argument("--rows", default=str(ROOT / "results/teacher_geom_accuracy_20261201/mf_data/eval_1F.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=4588)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", "1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 명시(GPU1 금지)")
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    gm = json.load(open(Path(a.grpo_run) / "train_meta.json"))
    if not (Path(a.grpo_run) / "final/done.json").exists():
        raise RuntimeError("GRPO final 미완료")
    exact_fp32_attention(torch.float32)
    proc = AutoProcessor.from_pretrained(gm["sft_base"], min_pixels=gm["pixels"], max_pixels=gm["pixels"])
    proc.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(gm["sft_base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(Path(gm["sft_run"]) / "final")).merge_and_unload()
    model = PeftModel.from_pretrained(model, str(Path(a.grpo_run) / "final")).merge_and_unload()
    patch_per_image_visual(model)
    model.to("cuda").eval()
    rows = [json.loads(l) for l in open(a.rows)]
    si, sn = map(int, a.shard.split("/")); rows = rows[si::sn]
    done = set()
    if Path(a.out).exists():
        lines = [x for x in open(a.out).read().split("\n") if x.strip()]
        good = []
        for x in lines:
            try:
                r = json.loads(x); good.append(x); done.add((r["token"], r["cam"]))
            except json.JSONDecodeError:
                print("잘린 줄 제거 후 재개", flush=True)
        open(a.out, "w").write("\n".join(good) + ("\n" if good else ""))
    todo = [r for r in rows if (r["token"], r["cam"]) not in done]
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>"); eot_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    f = open(a.out, "a"); t0 = time.time(); n = 0
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(r["imgs"]) + [{"type": "text", "text": r["prompt"]}]}],
                                          tokenize=False, add_generation_prompt=True) for r in chunk]
        imgs = [Image.open(p).convert("RGB") for r in chunk for p in r["imgs"]]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        outs, stops = decode_batch(model, enc, a.max_new_tokens, [end_id, eot_id])
        for r, ids, st in zip(chunk, outs, stops):
            f.write(json.dumps(dict(token=r["token"], cam=r["cam"], gen_text=proc.tokenizer.decode(ids, skip_special_tokens=False),
                                    n_new=len(ids), hit_max=st is None,
                                    stop=None if st is None else ("im_end" if st == end_id else "endoftext"))) + "\n")
        f.flush(); n += len(chunk)
        print(f"[{time.strftime('%H:%M:%S')}] {len(done) + n}/{len(rows)} {(time.time() - t0) / n:.3f} s/행", flush=True)
    print("생성 끝", flush=True)


if __name__ == "__main__":
    main()
