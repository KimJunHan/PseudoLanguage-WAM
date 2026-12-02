# 수정(2026-11-26): 생성 중 잡은 18 층 은닉(gen_wm_cache.py) = 프롬프트+답 전체 순전파(교사 강제)의 같은 위치 은닉 인지 GPU 로 확인 — 새 파일.
"""사용: CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python tools/teacher_world_model/wm_full/check_cache_equiv.py --run <교사 실행> --rows <행 jsonl>
         --gen <gen_wm_cache 출력 jsonl> --stage <stage 폴더> --fmt v1|v2 --n 8
행마다 생성 문자열(gen_text)을 그대로 토큰화하지 않고 gen jsonl 의 n_new 와 같은지 확인한 뒤, 배치 1 로 전체 순전파 → 같은 줄 평균 → 저장된 토큰과 최대 차.
판정(보고): 저장이 bf16 이라 bf16 으로 맞춘 뒤 최대 상대 차 ≤ 1e-2 이면 동치로 본다(배치 패딩·KV 캐시 경로의 fp32 수치 차 범위)."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
for p in ("tools/teacher_geom_pilot", "tools/teacher_world_model/wm_pilot", "tools/vla_teacher", "tools/teacher_world_model/wm_full"):
    sys.path.insert(0, str(ROOT / p))
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import exact_fp32_attention  # noqa: E402
import wm_pool as WP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--run", "--rows", "--gen", "--stage"):
        ap.add_argument(k, required=True)
    ap.add_argument("--fmt", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    meta = json.load(open(Path(a.run) / "train_meta.json"))
    exact_fp32_attention(torch.float32)
    proc = AutoProcessor.from_pretrained(meta["base"], min_pixels=meta["args"]["pixels"], max_pixels=meta["args"]["pixels"])
    model = Qwen2VLForConditionalGeneration.from_pretrained(meta["base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(Path(a.run) / "final")).merge_and_unload()
    patch_per_image_visual(model); model.to("cuda").eval()
    cap = {}
    model.model.layers[17].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    rows = {(r["token"], r["cam"]): r for r in map(json.loads, open(a.rows))}
    gens = [json.loads(l) for l in open(a.gen)][:a.n]
    res = []
    for g in gens:
        r = rows[(g["token"], g["cam"])]
        st = torch.load(Path(a.stage) / f"{g['token']}__{g['cam']}.pt", weights_only=True)
        text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(r["imgs"]) + [{"type": "text", "text": r["prompt"]}]}],
                                        tokenize=False, add_generation_prompt=True)
        enc = proc(text=[text], images=[Image.open(p).convert("RGB") for p in r["imgs"]], return_tensors="pt").to("cuda")
        ids = st["ids"].long()[None].to("cuda")   # 생성 때 저장한 토큰 그대로(재토큰화 차이 배제)
        if ids.shape[1] != g["n_new"]:
            raise RuntimeError(f"저장 토큰 {ids.shape[1]} != n_new {g['n_new']}")
        full = torch.cat([enc["input_ids"], ids], 1); am = torch.ones_like(full)
        # 수정(11-26): HF 4.46.3 의 model(...) 은 position_ids 를 주지 않으면 M-RoPE 가 아닌 1 차원 위치를 쓴다(get_rope_index 는 generate 준비에서만)
        #   → 교사 학습(train_wm_sft.py:97)·생성과 같은 M-RoPE 위치로 교사 강제 순전파(처음 판에서 차 0.03–0.06 의 원인).
        with torch.no_grad():
            emb = model.model.embed_tokens(full)
            img = model.visual(enc["pixel_values"].type(model.visual.get_dtype()), grid_thw=enc["image_grid_thw"])
            msk = full == model.config.image_token_id
            emb = emb.masked_scatter(msk.unsqueeze(-1).expand_as(emb), img.to(emb.dtype))
            pos, _ = model.get_rope_index(full, enc["image_grid_thw"], None, am)
            model.model(input_ids=None, inputs_embeds=emb, attention_mask=am, position_ids=pos, use_cache=False, return_dict=True)
        Lp = enc["input_ids"].shape[1]
        hh = [cap["h"][0, Lp + k].float().cpu() for k in range(ids.shape[1] - (1 if g["hit_max"] else 0))]
        pooled, info = WP.pool_lines(proc.tokenizer, ids[0].tolist(), hh, a.fmt)
        ref = st["hidden"].float()
        if pooled.shape != ref.shape:
            res.append(dict(token=g["token"], cam=g["cam"], note=f"모양 {tuple(pooled.shape)} vs {tuple(ref.shape)}")); continue
        rel = float(((pooled.to(torch.bfloat16).float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))) if ref.numel() else 0.0
        res.append(dict(token=g["token"], cam=g["cam"], n_obj=info["n_obj"], max_rel_diff=rel))
        print(res[-1], flush=True)
    ok = [x for x in res if "max_rel_diff" in x]
    out = dict(rows=res, n_compared=len(ok), max_rel=max([x["max_rel_diff"] for x in ok], default=None),
               PASS=bool(ok) and len(ok) == len(res) and max(x["max_rel_diff"] for x in ok) <= 1e-2)   # 수정: 모양 불일치 행도 불통과(검토 2)
    json.dump(out, open(Path(a.stage).parent / "check_cache_equiv.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    sys.exit(0 if out["PASS"] else 1)   # 수정: 드라이버가 종료 코드로 판정


if __name__ == "__main__":
    main()
