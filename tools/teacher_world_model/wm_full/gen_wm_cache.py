# 수정(2026-11-26): 사용자 지시 "VRAM 최대·단축" — gen_wm_fast.py 사본. 생성과 동시에 18 층 은닉 상태를 잡아(별도 재순전파 없이) 물체 줄마다 평균한
#   토큰을 행별 파일로 남긴다(재캐시 12 h 단계를 생성에 합침). 인과 어텐션이라 생성 중 i 번째 답 토큰을 넣을 때의 층 출력 = 프롬프트+답 전체 순전파의
#   같은 위치 출력(수치 오차 범위; v2 추출기도 18 층 = model.model.layers[17] 출력). 상한 도달 행은 마지막 토큰이 넣어지지 않아 그 토큰 은닉이 없다(기록).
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


CAP = {"on": False, "h": None}


@torch.no_grad()
def decode_batch(model, enc, max_new, stop_ids, hid=None):
    """hid: 행별 리스트(입력 순서) — 각 생성 토큰을 넣을 때의 18 층 출력(D,) 을 쌓는다(None 이면 잡지 않음)."""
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
        CAP["on"] = hid is not None
        h = model.model(input_ids=None, inputs_embeds=e, attention_mask=am, position_ids=p, past_key_values=cache,
                        use_cache=True, return_dict=True, cache_position=torch.tensor([cur], device=ids.device)).last_hidden_state
        if hid is not None:
            hc = CAP["h"][:, 0].float().cpu()
            for k, r in enumerate(rows):
                hid[r].append(hc[k])
            CAP["on"] = False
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
    ap.add_argument("--stage_dir", required=True, help="행별 물체 토큰 파일 <token>__<cam>.pt 를 쓸 폴더")
    ap.add_argument("--fmt", choices=["v1", "v2"], required=True)
    ap.add_argument("--layer", type=int, default=18)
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
    L = model.model.layers[a.layer - 1]
    L.register_forward_hook(lambda m, i, o: CAP.__setitem__("h", o[0]) if CAP["on"] else None)
    sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_full"))
    import wm_pool as WP
    Path(a.stage_dir).mkdir(parents=True, exist_ok=True)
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
    # 검토 2: 같은 조각을 두 프로세스가 동시에 쓰지 않게 잠금(못 잡으면 바로 끝냄)
    import fcntl
    lk = open(str(a.out) + ".lock", "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{a.out} 를 다른 프로세스가 쓰는 중 — 중복 실행 거부")
    # 검토 2: 재개해도 배치 구성이 같도록 배치 경계를 전체 행 기준으로 고정 — 덜 된 배치는 통째로 다시 생성하고 없는 행만 쓴다
    todo = rows
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>"); eot_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    f = open(a.out, "a"); t0 = time.time(); n_done = 0
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        if all((r["token"], r["cam"], r.get("probe")) in done for r in chunk):
            continue
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(r["imgs"]) + [{"type": "text", "text": r["prompt"]}]}],
                                          tokenize=False, add_generation_prompt=True) for r in chunk]
        imgs = [Image.open(p).convert("RGB") for r in chunk for p in r["imgs"]]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        hid = [[] for _ in chunk]
        outs, stops = decode_batch(model, enc, a.max_new_tokens, [end_id, eot_id], hid)
        for r, ids, st, hh in zip(chunk, outs, stops, hid):
            if (r["token"], r["cam"], r.get("probe")) in done:
                continue
            pooled, info = WP.pool_lines(proc.tokenizer, ids, hh, a.fmt, D=model.config.hidden_size)
            sp = Path(a.stage_dir) / f"{r['token']}__{r['cam']}.pt"
            torch.save(dict(hidden=pooled.to(torch.bfloat16), ids=torch.tensor(ids, dtype=torch.int32), **info), str(sp) + ".tmp"); os.replace(str(sp) + ".tmp", sp)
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
    cost = dict(generator="gen_wm_cache(pruned greedy + 18층 줄 평균)", max_new_tokens=a.max_new_tokens, s_per_cam_image=el / max(n_done, 1), s_per_sample_6cam=6 * el / max(n_done, 1),
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, hidden_dim=model.config.hidden_size,
                n_layers=model.config.num_hidden_layers, batch=a.batch, sdpa=sdpa, n=n_done,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    json.dump(cost, open(str(a.out) + ".cost.json", "w"), indent=1)
    print(json.dumps(cost), flush=True)
    if a.check_against:
        raise SystemExit("--check_against 는 이 사본에서 지원하지 않음")

if __name__ == "__main__":
    main()
