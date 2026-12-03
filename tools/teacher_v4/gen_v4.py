# 수정(2026-12-03): 교사 v4 탐욕 생성(파일럿 E1000·val 판정용) — 새 파일. 캐시(은닉) 저장 없음, 답 문자열만.
"""입력 = SFT 와 같은 프롬프트(system data, v4 지시문, 영상 12 장 bicubic 896×448). 병합 교사(bf16, SDPA, 영상별 시각 인코더).
prefill 메모리: transformers 4.46 Qwen2-VL 는 generate prefill 에서 프롬프트 전 위치 로짓(B×L×151,657, fp32 변환)을 만든다 — 배치 16·L 7.1k 면
≈ 69 GB 라 ablation-1·오늘 측정의 OOM 원인. lm_head 를 '마지막 위치만' 계산하도록 감싼다(탐욕 생성 결과 동일: generate 는 마지막 위치 로짓만 씀).
사용: python tools/teacher_v4/gen_v4.py --model <merged> --tokens <json: {"tokens":[...]}> --split train --out <jsonl> [--batch 8]"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=1400)
    ap.add_argument("--max_vram_gb", type=float, default=30.0)
    a = ap.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
    import extract_teacher_cache_v2 as X
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / tot), 0)
    want = json.load(open(a.tokens))["tokens"]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["token"] for l in open(a.out)}
    recs = {}
    for line in open(os.path.join(ROOT, f"data/vla_teacher/v4/teacher_gt_{a.split}.jsonl")):
        k = line.find('"token": "'); t = line[k + 10:k + 42]
        if t in want and t not in done:
            recs[t] = json.loads(line)
    todo = [t for t in want if t in recs]
    print(f"생성 대상 {len(todo)} (완료 {len(done)})", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    proc.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    X.patch_visual_per_image(model)
    head = model.lm_head

    class LastOnly(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m; self.weight = m.weight

        def forward(self, h):
            return self.m(h[:, -1:, :])
    model.lm_head = LastOnly(head)
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    f = open(a.out, "a")
    t0 = time.time(); n = 0
    for i in range(0, len(todo), a.batch):
        bt = todo[i:i + a.batch]
        texts, imgs = [], []
        for t in bt:
            r = recs[t]
            msgs = S.build_messages(S.system_text(r, "data"), S.build_user_text(r), 6 * (len(r["cams_past"]) + 1))
            texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs += SV.load_images_v4(r)
        b = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**b, max_new_tokens=a.max_new, do_sample=False, eos_token_id=end_id, pad_token_id=proc.tokenizer.pad_token_id)
        gen = out[:, b["input_ids"].shape[1]:]
        for t, g in zip(bt, gen):
            ids = g.tolist()
            hit = end_id not in ids
            if not hit:
                ids = ids[:ids.index(end_id)]
            txt = proc.tokenizer.decode(ids, skip_special_tokens=False)
            f.write(json.dumps(dict(token=t, gen_text=txt, n_gen=len(ids), hit_max=hit)) + "\n")
        f.flush(); n += len(bt)
        print(f"{n}/{len(todo)} {(time.time() - t0) / n:.2f} s/표본 peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    print("생성 끝", flush=True)


if __name__ == "__main__":
    main()
