# 수정(2026-12-03): 교사 v4 입력 해상도(448×896) 비용 실측 — 새 파일. 학습·생성 결과물 없음(측정만).
"""공유 GPU 에서 메모리 상한(--cap_gb)을 걸고 잰다(다른 작업 보호: 상한을 넘으면 이 프로세스만 OOM).
  infer : Qwen2-VL-2B bf16·SDPA·영상별 시각 인코더 — F 프레임 × 6 캠 영상(448×896, bicubic) + 텍스트 ~800 토큰 →
          prefill 시간, 디코드 N 토큰 시간, 최대 메모리. 배치 1.
  sft   : fp32·LLM 층 L 개만 남긴 축소 모델(시각 동결·no_grad, 실제 SFT 와 같은 embed_inputs 경로), gradient checkpointing,
          SDPA 커널 = math 또는 efficient, 정답 위치만 lm_head. 층 2 개·4 개의 최대 메모리 차 → 층당 기울기, 절편 → 28 층 외삽.
출력 JSON 한 줄(stdout)."""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import sft_common as S  # noqa: E402

H, W = 448, 896
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]


def images(F):
    import glob
    out = []
    for f in range(F):
        for c in CAMS:
            p = sorted(glob.glob(os.path.join(ROOT, f"data/nuscenes/samples/{c}/*.jpg")))[f]
            out.append(Image.open(p).convert("RGB").resize((W, H), Image.BICUBIC))
    return out


def build(proc, F, ans_tokens):
    imgs = images(F)
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "describe " * 780}]
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    text = text + ("x " * ans_tokens)
    b = proc(text=[text], images=imgs, return_tensors="pt")
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["infer", "sft"], required=True)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--cap_gb", type=float, default=9.0)
    ap.add_argument("--decode", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--sdpa", choices=["math", "efficient"], default="efficient")
    ap.add_argument("--ans", type=int, default=1300)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(a.cap_gb * 2 ** 30 / tot, 1.0), 0)
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    mp = os.path.join(ROOT, "ckpts/qwen2-vl-2b")
    proc = AutoProcessor.from_pretrained(mp, min_pixels=H * W, max_pixels=H * W)
    res = dict(mode=a.mode, frames=a.frames, H=H, W=W)
    if a.mode == "infer":
        b = build(proc, a.frames, 0)
        model = Qwen2VLForConditionalGeneration.from_pretrained(mp, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
        import extract_teacher_cache_v2 as X
        X.patch_visual_per_image(model)
        b = {k: v.to(dev) for k, v in b.items()}
        res["seq_prompt"] = int(b["input_ids"].shape[1]); res["vis_tokens"] = int((b["input_ids"] == model.config.image_token_id).sum())
        res["grid_thw"] = b["image_grid_thw"][0].tolist()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            out = model(**b, use_cache=True)
        torch.cuda.synchronize(); res["prefill_s"] = time.time() - t0
        del out
        t0 = time.time()
        with torch.no_grad():
            r = model.generate(**b, max_new_tokens=a.decode, min_new_tokens=a.decode, do_sample=False)
        torch.cuda.synchronize(); gen = time.time() - t0
        res["generate_total_s"] = gen; res["decode_s_per_tok"] = (gen - res["prefill_s"]) / a.decode
        res["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    else:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(a.sdpa == "efficient")
        torch.backends.cuda.enable_math_sdp(a.sdpa == "math")
        b = build(proc, a.frames, a.ans)
        model = Qwen2VLForConditionalGeneration.from_pretrained(mp, torch_dtype=torch.float32, attn_implementation="sdpa")
        model.model.layers = model.model.layers[:a.layers]; model.config.num_hidden_layers = a.layers
        model.to(dev); model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        for l in model.model.layers:   # LoRA 대용: 층마다 작은 학습 파라미터(q_proj bias) — 활성값·역전파 경로는 같다
            l.self_attn.q_proj.bias.requires_grad_(True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        b = {k: v.to(dev) for k, v in b.items()}
        ids = b["input_ids"]; L = ids.shape[1]
        res["seq_total"] = int(L); res["vis_tokens"] = int((ids == model.config.image_token_id).sum())
        torch.cuda.reset_peak_memory_stats(); base_mem = torch.cuda.memory_allocated()
        t0 = time.time()
        emb = S.embed_inputs(model, ids, b["pixel_values"], b["image_grid_thw"])
        pos, _ = model.get_rope_index(ids, b["image_grid_thw"], None, b["attention_mask"])
        hs = model.model(inputs_embeds=emb, position_ids=pos, attention_mask=b["attention_mask"], use_cache=False).last_hidden_state
        hsa = hs[:, -a.ans:]
        logits = model.lm_head(hsa).float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, -a.ans:].reshape(-1))
        loss.backward(); torch.cuda.synchronize()
        res["step_s"] = time.time() - t0
        res["weights_gb"] = base_mem / 2 ** 30
        res["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        res.update(layers=a.layers, sdpa=a.sdpa, ans=a.ans)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
