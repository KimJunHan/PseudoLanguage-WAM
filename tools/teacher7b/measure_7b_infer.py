# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 원본 Qwen2-VL(7B·2B, 어댑터 없음)의 교사 캐시 추출·B2D 교사 서버 경로 비용 측정.
"""캐시 추출기(extract_teacher_cache_{v2,navsim,b2d}.py run())·B2D 교사 서버와 같은 모양으로 돈다:
  생성 배치 16(왼쪽 패딩, greedy, min_new_tokens = max_new_tokens = 정답 토큰 수) → 생성 열 전체를 4 행씩 다시 순전파(lm_forward,
  mrope, layer-18 forward hook) → (L, D) bf16 CPU 복사. 시각 인코더는 영상 단위(추출기의 patch_visual_per_image 와 같은 방식).
다른 점(비용에 작은 영향, 문서에 명시): 원본 모델이라 특수 토큰·문법 제약 로짓 처리기가 없다(처리기는 토큰당 마스크 1 회),
  캐시 파일 저장(torch.save)·lm_head 일치 검사 생략. 입력 = prep_real_prompts.py 의 실제 프롬프트·영상(교사 A 배정 표본 16 개).

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tools/teacher7b/measure_7b_infer.py --model 7b --out results/teacher7b_prep_20261125
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vla_teacher"))
sys.path.insert(0, str(HERE))
from teacher_spec import TEACHERS  # noqa: E402


def patch_visual_per_image(model):
    import torch
    vis = model.visual
    orig = vis.forward

    def fwd(self, hidden_states, grid_thw):
        sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
        return torch.cat([orig(p, grid_thw=g[None]) for p, g in zip(hidden_states.split(sizes), grid_thw)], 0)

    vis.forward = types.MethodType(fwd, vis)


def gib(x):
    return round(x / 2**30, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(TEACHERS), default="7b")
    ap.add_argument("--datasets", default="b2d,nusc,navsim")
    ap.add_argument("--prompts", default="results/teacher7b_prep_20261125")
    ap.add_argument("--out", default="results/teacher7b_prep_20261125")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fwd_batch", type=int, default=4)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--reps", type=int, default=2, help="예열 1 회 뒤 측정 반복 수")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise SystemExit("이 측정은 GPU1 전용(CUDA_VISIBLE_DEVICES=1)")
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from sft_common import lm_forward

    spec = TEACHERS[a.model]
    res = dict(model=a.model, path=spec["path"], batch=a.batch, fwd_batch=a.fwd_batch, layer=a.layer, dtype="bf16", attn="sdpa",
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0), started=time.strftime("%F %T"), datasets={})
    t0 = time.time()
    model = Qwen2VLForConditionalGeneration.from_pretrained(spec["path"], torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    patch_visual_per_image(model)
    torch.cuda.synchronize()
    res["load_s"] = round(time.time() - t0, 1)
    res["weights_gib"] = gib(torch.cuda.memory_allocated())
    D = model.config.hidden_size
    assert D == spec["hidden"] and model.config.num_hidden_layers == spec["layers"], (D, model.config.num_hidden_layers)
    print(f"[load] {a.model} {res['load_s']} s, 가중치 {res['weights_gib']} GiB, D {D}", flush=True)

    for ds in a.datasets.split(","):
        doc = json.load(open(Path(a.prompts) / f"prompts_{ds}.json"))
        proc = AutoProcessor.from_pretrained(spec["path"], min_pixels=doc["pixels"], max_pixels=doc["pixels"])
        tok = proc.tokenizer
        tok.padding_side = "left"
        recs = (doc["records"] * ((a.batch + len(doc["records"]) - 1) // len(doc["records"])))[:a.batch]
        texts = [proc.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in recs]
        imgs = [Image.open(p).convert("RGB") for r in recs for p in r["images"]]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        n_pad = int((enc["attention_mask"] == 0).sum())
        enc = {k: v.to("cuda") for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        P = enc["input_ids"].shape[1]
        ans = doc["answer_tokens"]
        ids_of = tok.convert_tokens_to_ids
        gen_kw = dict(do_sample=False, min_new_tokens=ans, max_new_tokens=ans, eos_token_id=[ids_of("<|im_end|>"), ids_of("<|endoftext|>")],
                      pad_token_id=tok.pad_token_id, use_cache=True, temperature=None, top_p=None, top_k=None)
        n_img = doc["n_img"]
        g = enc["image_grid_thw"]
        per = [int(t * h * w) for t, h, w in g.tolist()]
        times = []
        torch.cuda.reset_peak_memory_stats()
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            ta = time.time()
            with torch.no_grad():
                out = model.generate(**enc, **gen_kw)
            torch.cuda.synchronize()
            tb = time.time()
            gen = out[:, P:]
            assert gen.shape[1] == ans, gen.shape
            full = torch.cat([enc["input_ids"], gen], 1)
            am = torch.cat([enc["attention_mask"], torch.ones_like(gen)], 1)
            hs = []
            for b0 in range(0, a.batch, a.fwd_batch):
                sl = slice(b0, b0 + a.fwd_batch)
                i0, i1 = n_img * b0, n_img * min(b0 + a.fwd_batch, a.batch)
                batch = dict(input_ids=full[sl], attention_mask=am[sl], pixel_values=enc["pixel_values"][sum(per[:i0]):sum(per[:i1])],
                             image_grid_thw=g[i0:i1])
                cap = {}
                hk = model.model.layers[a.layer - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
                with torch.no_grad():
                    lm_forward(model, batch, "mrope")
                hk.remove()
                hs.append(cap["h"].to(torch.bfloat16).cpu())
            torch.cuda.synchronize()
            tc = time.time()
            if rep > 0:
                times.append(dict(gen_s=tb - ta, fwd_s=tc - tb, total_s=tc - ta))
            print(f"[{ds}] rep {rep}: 생성 {tb - ta:.1f} s, 재순전파 {tc - tb:.1f} s", flush=True)
        H = hs[0]
        assert H.shape[-1] == D and torch.isfinite(H.float()).all()
        m = {k: sum(t[k] for t in times) / len(times) for k in times[0]}
        r = dict(prompt_tokens=P, left_pad_tokens=n_pad, answer_tokens=ans, images_per_sample=n_img, pixels=doc["pixels"],
                 gen_s_per_batch=round(m["gen_s"], 2), fwd_s_per_batch=round(m["fwd_s"], 2), total_s_per_batch=round(m["total_s"], 2),
                 s_per_sample=round(m["total_s"] / a.batch, 3), peak_alloc_gib=gib(torch.cuda.max_memory_allocated()),
                 peak_reserved_gib=gib(torch.cuda.max_memory_reserved()), hidden_row_bytes=D * 2,
                 decode_ms_per_token_batch=round(1000 * m["gen_s"] / ans, 1))
        res["datasets"][ds] = r
        print(f"[{ds}] {json.dumps(r, ensure_ascii=False)}", flush=True)
        del enc, out, full, am, hs
        torch.cuda.empty_cache()
    res["finished"] = time.strftime("%F %T")
    p = Path(a.out) / f"measure_{a.model}.json"
    json.dump(res, open(p, "w"), ensure_ascii=False, indent=1)
    print("[ok]", p, flush=True)


if __name__ == "__main__":
    main()
