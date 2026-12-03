# 수정(2026-12-03): 교사 v4H — 새 파일. 병합 교사(fp32 병합본) + reghead.pt 로 3D 머리 출력만 만든다(생성 없음).
"""프롬프트 = gen_v4 와 같은 조립(system data, v4 지시문, 12 장 bicubic 896×448). 언어 모델은 앞 18 층만 돌리고(머리 입력 = 18 층 출력 —
인과 어텐션이라 뒤 층·답 토큰과 무관, 결과 동일) layers[17] 출력(norm 전)을 잡는다 — 학습 때 hidden_states[18] 과 같은 텐서.
사용: python tools/teacher_v4h/infer_head_v4h.py --model <merged_fp32> --head <reghead.pt> --tokens <json> --split train|val --out <pkl>"""
import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import head_v4h as H  # noqa: E402
import sft_v4h as SH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max_vram_gb", type=float, default=24.0)
    ap.add_argument("--limit", type=int, default=0, help="스모크 전용")
    a = ap.parse_args()
    dev = S.require_gpu_env(allow_cpu=True)
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    if dev == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / tot), 0)
        print(f"[attn] {S.exact_fp32_attention(torch.float32)}", flush=True)
    want = json.load(open(a.tokens))["tokens"]
    if a.limit:
        want = want[:a.limit]
    res = {}
    if os.path.exists(a.out):
        res = pickle.load(open(a.out, "rb"))   # 이 스크립트 자체 산출(신뢰 경로)
    recs = {}
    ws = set(want)
    for line in open(os.path.join(ROOT, f"data/vla_teacher/v4/teacher_gt_{a.split}.jsonl")):
        k = line.find('"token": "'); t = line[k + 10:k + 42]
        if t in ws and t not in res:
            recs[t] = json.loads(line)
    todo = [t for t in want if t in recs]
    if len(todo) + len([t for t in want if t in res]) != len(want):
        raise SystemExit("요청 token 중 자료에 없는 것이 있다")
    gt = SH.head_gt(a.split)
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    proc.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.model.layers = model.model.layers[:SH.LAYER]
    model.to(dev).eval()
    head = H.RegHead3D().to(dev).eval()
    head.load_state_dict(torch.load(a.head, map_location="cpu"))
    cap = {}
    model.model.layers[SH.LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    img_id = model.config.image_token_id
    t0 = time.time()
    for i in range(0, len(todo), a.batch):
        bt = todo[i:i + a.batch]
        texts, imgs, rays = [], [], []
        for t in bt:
            r = recs[t]
            msgs = S.build_messages(S.system_text(r, "data"), S.build_user_text(r), 6 * (len(r["cams_past"]) + 1))
            texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs += SV.load_images_v4(r)
            rays.append(torch.from_numpy(SH.rays_for(r, gt[t])))
        b = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad():
            S.lm_forward(model, b, "mrope")
            feats = H.current_frame_feats(cap["h"], b["input_ids"], img_id)
            outs = head(feats, torch.stack(rays).to(dev))
        for j, t in enumerate(bt):
            res[t] = H.decode(outs, j)
        if (i // a.batch) % 25 == 0 or i + a.batch >= len(todo):
            pickle.dump(res, open(a.out + ".tmp", "wb")); os.replace(a.out + ".tmp", a.out)
            print(f"{len(res)}/{len(want)} {(time.time() - t0) / (i + len(bt)):.2f} s/표본", flush=True)
    pickle.dump(res, open(a.out + ".tmp", "wb")); os.replace(a.out + ".tmp", a.out)
    print("머리 추론 끝", flush=True)


if __name__ == "__main__":
    main()
