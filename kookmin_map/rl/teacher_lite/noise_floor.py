# 기준 자체의 수치 잡음 바닥: 같은 HF 문법 제약 생성(bf16)을 배치 크기만 바꿔(행 0 복제) 돌렸을 때 배치 1 기준과의 토큰 일치·은닉 cos.
#   서버는 배치 16(복제 채움)으로 돌린다 — 배치 크기가 bf16 커널 선택을 바꿔 토큰이 달라질 수 있다. 고속 경로 차이가 이 바닥 안이면 수치 잡음 수준.
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 .venvs/teacher/bin/python rl/teacher_lite/noise_floor.py --batch 4
import argparse, json, os, sys
VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
import b2d_teacher_shim as SH
B = SH.install(2040)
import sft_common as S
import answer_grammar as AG
import answer_grammar_b2d as AGB
import torch
from PIL import Image
from transformers import LogitsProcessorList, Qwen2VLForConditionalGeneration

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ANS, LAYER = 547, 18
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--ref", default="/workspace/sv/rl/teacher_lite/results_g/ref_bf16_g")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
vf = model.visual.forward
model.visual.forward = lambda hs, grid_thw: torch.cat([vf(p, grid_thw=g[None]) for p, g in zip(hs.split([int(t*h*w) for t, h, w in grid_thw.tolist()]), grid_thw)], 0)
proc = S.make_processor(a.model, 200 * 28 * 28); tok = proc.tokenizer; tok.padding_side = "left"
G = AGB.load(tok, AGB.MASK_FILE)
sys0 = S.system_text({}, "qwen_default")
cap = {}
model.model.layers[LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
meta = json.load(open(os.path.join(a.frames, "meta.json")))
rows = []
for k in range(min(a.n, len(meta))):
    d = os.path.join(a.frames, f"{k:03d}")
    imgs = [Image.open(f"{d}/prev_{c}.jpg").convert("RGB") for c in CAMS] + [Image.open(f"{d}/cur_{c}.jpg").convert("RGB") for c in CAMS]
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    prompt = proc.apply_chat_template(S.build_messages(sys0, text, 12), tokenize=False, add_generation_prompt=True)
    enc = proc(text=[prompt] * a.batch, images=imgs * a.batch, return_tensors="pt", padding=True)
    enc = {kk: vv.cuda() for kk, vv in enc.items()}; enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
    P = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, min_new_tokens=ANS, max_new_tokens=ANS, use_cache=True, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList([AG.make_logits_processor(G, P, a.batch)]))
        full = out[:1]
        S.lm_forward(model, dict(input_ids=full, attention_mask=torch.ones_like(full), pixel_values=enc["pixel_values"][:enc["pixel_values"].shape[0] // a.batch],
                                 image_grid_thw=enc["image_grid_thw"][:12]), "mrope")
    ref = torch.load(os.path.join(a.ref, f"{k:03d}.pt"), weights_only=False)
    g, r = out[0, P:].cpu(), ref["ids"][0, P:]
    mm = (g != r).nonzero()
    cs = torch.nn.functional.cosine_similarity(cap["h"][0].float().cpu(), ref["H"].float(), dim=-1)
    row = dict(k=k, batch=a.batch, tok_match=float((g == r).float().mean()), first_diff=int(mm[0]) if len(mm) else ANS,
               cos_ans=float(cs[P:].mean()), rows_same=bool(all(torch.equal(out[0], out[i]) for i in range(a.batch))))
    rows.append(row); print(json.dumps(row), flush=True)
summ = {kk: round(sum(r[kk] for r in rows) / len(rows), 4) for kk in ("tok_match", "first_diff", "cos_ans")}
print("SUMMARY", json.dumps(dict(batch=a.batch, **summ)), flush=True)
json.dump(dict(summary=summ, rows=rows), open(f"/workspace/sv/rl/teacher_lite/results_g/noise_floor_b{a.batch}.json", "w"), indent=1)
