# 수정(2026-11-26): 사용자 지시 "2B 세계 모델 SFT 사전 시험" — 새 파일(tools/teacher_geom_pilot/gen_pcg_fast.py 사본).
"""바뀐 점: 행마다 영상 1–2 장·행의 prompt 를 쓴다. 복호(끝난 행 즉시 제거하는 탐욕 복호 — 원본 docstring 참고)는 그대로.
생성 상한 = data/stats.json 의 max_new_tokens(평가 정답 최대 토큰 × 1.3). 상한에 닿은 행은 hit_max 로 기록·채점(버리지 않음).
출력 jsonl = {token, cam, gen_text, n_new, hit_max, stop[, probe]}."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]   # 사본 위치가 한 단계 깊다
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import exact_fp32_attention  # noqa: E402


@torch.no_grad()
def decode_batch(model, enc, max_new, stop_ids):
    from transformers import DynamicCache
    ids, am = enc["input_ids"], enc["attention_mask"]
    B, L = ids.shape
    emb = model.model.embed_tokens(ids)
    img = model.visual(enc["pixel_values"].type(model.visual.get_dtype()), grid_thw=enc["image_grid_thw"])
    m = ids == model.config.image_token_id
    if int(m.sum()) != img.shape[0]:
        raise ValueError("영상 토큰 수 불일치")
    emb = emb.masked_scatter(m.unsqueeze(-1).expand_as(emb), img.to(emb.dtype))
    pos, deltas = model.get_rope_index(ids, enc["image_grid_thw"], None, am)
    cache = DynamicCache()
    h = model.model(input_ids=None, inputs_embeds=emb, attention_mask=am, position_ids=pos, past_key_values=cache,
                    use_cache=True, return_dict=True, cache_position=torch.arange(L, device=ids.device)).last_hidden_state
    nxt = model.lm_head(h[:, -1]).argmax(-1)
    rows = list(range(B)); out = [[] for _ in range(B)]; stop = [None] * B
    stop_set = set(stop_ids)
    cur = L
    for t in range(max_new):
        tok = nxt.tolist()
        keep = []
        for k, (r, tk) in enumerate(zip(rows, tok)):
            if tk in stop_set:
                stop[r] = tk
            else:
                out[r].append(tk)
                if len(out[r]) < max_new:
                    keep.append(k)
        if not keep:
            break
        if len(keep) < len(rows):
            ki = torch.tensor(keep, device=ids.device)
            for li in range(len(cache.key_cache)):
                cache.key_cache[li] = cache.key_cache[li].index_select(0, ki)
                cache.value_cache[li] = cache.value_cache[li].index_select(0, ki)
            am = am.index_select(0, ki); deltas = deltas.index_select(0, ki); nxt = nxt.index_select(0, ki)
            rows = [rows[k] for k in keep]
        am = torch.cat([am, am.new_ones(len(rows), 1)], 1)
        p = (cur + deltas).view(1, -1, 1).expand(3, -1, 1)
        e = model.model.embed_tokens(nxt.view(-1, 1))
        h = model.model(input_ids=None, inputs_embeds=e, attention_mask=am, position_ids=p, past_key_values=cache,
                        use_cache=True, return_dict=True, cache_position=torch.tensor([cur], device=ids.device)).last_hidden_state
        nxt = model.lm_head(h[:, -1]).argmax(-1)
        cur += 1
    return out, stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=0, help="0 = data/stats.json 의 max_new_tokens")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check_against", default="", help="HF generate 출력 jsonl — 같은 행의 gen_text 일치율 출력(점검용)")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, ""):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 를 명시할 것")
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    meta = json.load(open(Path(a.run) / "train_meta.json"))
    if not (Path(a.run) / "final/done.json").exists():
        raise RuntimeError(f"{a.run}/final 학습이 끝나지 않았다")
    sdpa = exact_fp32_attention(torch.float32)
    proc = AutoProcessor.from_pretrained(meta["base"], min_pixels=meta["args"]["pixels"], max_pixels=meta["args"]["pixels"])
    proc.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(meta["base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(Path(a.run) / "final")).merge_and_unload()
    patch_per_image_visual(model)
    model.to("cuda").eval()
    if not a.max_new_tokens:
        a.max_new_tokens = json.load(open(ROOT / "results/teacher_world_model_20261126/wm_pilot/data/stats.json"))["max_new_tokens"]
    print(f"생성 상한 {a.max_new_tokens}", flush=True)
    rows = [json.loads(l) for l in open(ROOT / a.rows)]
    si, sn = map(int, a.shard.split("/"))
    rows = rows[si::sn]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    if Path(a.out).exists():
        lines = open(a.out).read().split("\n")
        if lines and lines[-1].strip():   # 검토 A: 마지막 줄이 잘린 채 죽었으면 그 줄만 다시 만든다(파일을 완전한 줄까지로 되돌림)
            try:
                json.loads(lines[-1])
            except json.JSONDecodeError:
                print(f"잘린 마지막 줄 제거 후 재개: {lines[-1][:80]!r}", flush=True)
                lines = lines[:-1]
                open(a.out, "w").write("\n".join(lines) + ("\n" if lines else ""))
        for l in (x for x in lines if x.strip()):
            r = json.loads(l); done.add((r["token"], r["cam"], r.get("probe")))
    todo = [r for r in rows if (r["token"], r["cam"], r.get("probe")) not in done]
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>"); eot_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    f = open(a.out, "a"); t0 = time.time(); n_done = 0
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(r["imgs"]) + [{"type": "text", "text": r["prompt"]}]}],
                                          tokenize=False, add_generation_prompt=True) for r in chunk]
        imgs = [Image.open(p).convert("RGB") for r in chunk for p in r["imgs"]]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        outs, stops = decode_batch(model, enc, a.max_new_tokens, [end_id, eot_id])
        for r, ids, st in zip(chunk, outs, stops):
            stop_tok = None if st is None else ("im_end" if st == end_id else "endoftext")
            txt = proc.tokenizer.decode(ids, skip_special_tokens=False)
            rec = dict(token=r["token"], cam=r["cam"], gen_text=txt, n_new=len(ids), hit_max=st is None, stop=stop_tok)
            if "probe" in r:
                rec["probe"] = r["probe"]
            f.write(json.dumps(rec) + "\n")
        f.flush(); n_done += len(chunk)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {len(done) + n_done}/{len(rows)}  {el / n_done:.3f} s/캠영상  "
              f"남은 {(len(todo) - n_done) * el / n_done / 3600:.2f} h", flush=True)
    el = time.time() - t0
    cost = dict(generator="gen_wm_fast(pruned greedy)", max_new_tokens=a.max_new_tokens, s_per_cam_image=el / max(n_done, 1), s_per_sample_6cam=6 * el / max(n_done, 1),
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, hidden_dim=model.config.hidden_size,
                n_layers=model.config.num_hidden_layers, batch=a.batch, sdpa=sdpa, n=n_done,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    json.dump(cost, open(str(a.out) + ".cost.json", "w"), indent=1)
    print(json.dumps(cost), flush=True)
    if a.check_against:
        raise SystemExit("--check_against 는 이 사본에서 지원하지 않음")

if __name__ == "__main__":
    main()
