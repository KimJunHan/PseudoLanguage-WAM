# 수정(2026-11-26): tools/teacher_geom_pilot/gen_pcg_fast.py 의 사본 — PCG v2 형식(pcg_common_v2)·v2 자료 경로만 바꿈(그 밖 동일). 원본은 건드리지 않음.
# 수정(2026-11-25 18:30): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. 생성 속도 근본 수정(gen_pcg.py 대체, 같은 출력 형식).
"""원인(실측): HF generate(4.46.3)는 끝난 행도 배치에 남겨 매 step 계산한다. step 비용이 행 수에 비례(2B fp32: 배치 24 → 28 ms,
배치 96 → 110 ms, 행당 ≈ 1.15 ms)하고, 생성 상한(2,600)까지 반복하는 행(학습된 2B 에서 약 6 %)이 배치에 하나만 있어도 배치 전체가
2,600 step 을 돈다 → 실제 답 평균 ≈ 200 토큰인데 계산의 대부분이 끝난 행의 채움 토큰이다(2.6–3.0 s/캠 영상).
수정: 같은 탐욕 복호를 직접 돌리면서 끝난 행(<|im_end|> 또는 <|endoftext|>)을 배치·KV 캐시·마스크·rope_deltas 에서 즉시 빼낸다.
  - 프리필: 시각 인코더(영상 단위, pcg_model) + get_rope_index(M-RoPE) — HF generate 와 같은 위치.
  - 복호 step: 위치 = cache_position + rope_deltas (transformers prepare_inputs_for_generation 과 같은 식), 마지막 위치만 lm_head.
  - 생성 상한·종료 토큰·탐욕 규칙 불변 → 상한에 닿는 반복 행도 그대로 남아 hit_max 로 기록·채점된다(건너뛰지 않음).
동치 점검: 같은 행·같은 배치 구성에서 HF generate 출력(gen_pcg.py)과 문자열 비교(--check_against).
출력 jsonl·비용 기록 형식은 gen_pcg.py 와 같다."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]  # 수정: 사본 위치가 한 단계 깊음
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common_v2 as P  # noqa: E402  # 수정(2026-11-26): v2 형식(개수 먼저·u 순서)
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
    ap.add_argument("--rows", default="results/teacher2b_geom_20261126/pcgv2/data/eval_trainsubB.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=2600)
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
    tmpl = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "{PROMPT}"}]}],
                                    tokenize=False, add_generation_prompt=True)
    rows = [json.loads(l) for l in open(ROOT / a.rows)]
    si, sn = map(int, a.shard.split("/"))
    rows = rows[si::sn]
    if a.limit:
        rows = rows[:a.limit]
    if meta.get("prompt") != P.PROMPT:   # 수정(검토 C6): 학습·생성 지시문 일치 확인
        raise RuntimeError("train_meta 의 지시문이 v2 PROMPT 와 다르다")
    done = set()
    if Path(a.out).exists():
        # 수정(검토 C1): 중지로 마지막 줄이 잘렸으면 그 줄만 버리고 다시 쓴다(완결된 줄은 그대로)
        txt = open(a.out).read(); keep = []
        for l in txt.split("\n"):
            if not l:
                continue
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                print(f"잘린 줄 버림: {l[:80]}", flush=True); continue
            keep.append(l); done.add((r["token"], r["cam"]))
        if len(keep) != len([l for l in txt.split("\n") if l]) or (txt and not txt.endswith("\n")):
            open(a.out, "w").write("".join(k + "\n" for k in keep))
    todo = [r for r in rows if (r["token"], r["cam"]) not in done]
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>"); eot_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    f = open(a.out, "a"); t0 = time.time(); n_done = 0
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        texts = [tmpl.replace("{PROMPT}", P.PROMPT.format(cam=P.CAM_TEXT[r["cam"]])) for r in chunk]
        imgs = [Image.open(r["img"]).convert("RGB") for r in chunk]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        outs, stops = decode_batch(model, enc, a.max_new_tokens, [end_id, eot_id])
        for r, ids, st in zip(chunk, outs, stops):
            stop_tok = None if st is None else ("im_end" if st == end_id else "endoftext")
            txt = proc.tokenizer.decode(ids, skip_special_tokens=False)
            f.write(json.dumps(dict(token=r["token"], cam=r["cam"], gen_text=txt, n_new=len(ids), hit_max=st is None,
                                    stop=stop_tok)) + "\n")
        f.flush(); n_done += len(chunk)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {len(done) + n_done}/{len(rows)}  {el / n_done:.3f} s/캠영상  "
              f"남은 {(len(todo) - n_done) * el / n_done / 3600:.2f} h", flush=True)
    el = time.time() - t0
    cost = dict(generator="gen_pcg_fast(pruned greedy)", s_per_cam_image=el / max(n_done, 1), s_per_sample_6cam=6 * el / max(n_done, 1),
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, hidden_dim=model.config.hidden_size,
                n_layers=model.config.num_hidden_layers, batch=a.batch, sdpa=sdpa, n=n_done,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    json.dump(cost, open(str(a.out) + ".cost.json", "w"), indent=1)
    print(json.dumps(cost), flush=True)
    if a.check_against:
        ref = {(r["token"], r["cam"]): r["gen_text"] for r in map(json.loads, open(a.check_against))}
        mine = [json.loads(l) for l in open(a.out)]
        both = [(r["gen_text"], ref[(r["token"], r["cam"])]) for r in mine if (r["token"], r["cam"]) in ref]
        same = sum(x == y for x, y in both)
        po = [(len(P.parse_answer(x)[0]), len(P.parse_answer(y)[0])) for x, y in both]
        print(json.dumps(dict(check_n=len(both), identical=same, obj_count_equal=sum(p == q for p, q in po))), flush=True)


if __name__ == "__main__":
    main()
