# 교사(Qwen2-VL-2B, B2D 병합 fold A) 경량화 측정 — 지연·메모리·충실도.
#   저장소 OnlineTeacherB2D.infer 와 같은 입력(12 영상 prev_first, 영상당 200·28·28 화소, 같은 시스템·user 프롬프트,
#   547 토큰 탐욕 생성, 영상 1 장씩 시각 인코더)을 쓰되, 문법 마스크·GT stats 파일이 이 서버에 없어 문법 제약은 끈다
#   (생성 길이는 min=max=547 로 고정 → 지연은 같은 양의 계산). 충실도:
#     tok_match : bf16 기준 생성 토큰과 같은 비율(자유 생성 — 문법 제약 시 실제 차이는 이보다 작을 것)
#     cos_ctx / cos_ans : bf16 생성 열을 그대로 넣은 강제 순전파(teacher forcing)의 layer-18 은닉 cos (학생이 받는 값)
#   변형: bf16 | int8wo | int4wo (torchao, LM 선형층) | bnb8 | nf4 (bitsandbytes) | ctx (stage1 경로: 생성 없이 프롬프트 prefill 18 층만)
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 .venvs/teacher/bin/python rl/teacher_lite/bench_teacher.py --variant bf16
import argparse
import json
import os
import sys
import time

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
import b2d_teacher_shim as SH  # noqa: E402

B = SH.install(2040)
import sft_common as S  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ANS, LAYER = 547, 18

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="bf16")
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--grammar", action="store_true",
                help="서버와 같게: 문법(answer_grammar_b2d) 적재 → stats.json 의 ttc_gap(1.1 m)이 프롬프트에 들어감 + 문법 제약 생성. 기준 = ref_bf16_g")
a = ap.parse_args()
REF = "ref_bf16_g" if a.grammar else "ref_bf16"
os.makedirs(os.path.join(a.out, REF), exist_ok=True)
v = a.variant

t0 = time.time()
kw = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
if v in ("bnb8", "nf4"):
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"]) if v == "bnb8" else
                                 BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                                    llm_int8_skip_modules=["visual", "lm_head"]))
    kw["device_map"] = "cuda"
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, **kw).eval()
if v not in ("bnb8", "nf4"):
    model.to("cuda")
if v in ("int8wo", "int4wo"):
    from torchao.quantization import int4_weight_only, int8_weight_only, quantize_
    quantize_(model.model, int8_weight_only() if v == "int8wo" else int4_weight_only(group_size=128))
torch.set_float32_matmul_precision("highest")          # torchao.quantize_ 가 TF32 로 바꾼 전역 설정 원복
S_vis = model.visual.forward


def vis_fwd(hidden_states, grid_thw):                     # 영상 1 장씩(캐시 생성과 같음)
    sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
    return torch.cat([S_vis(p, grid_thw=g[None]) for p, g in zip(hidden_states.split(sizes), grid_thw)], 0)


model.visual.forward = vis_fwd
proc = S.make_processor(a.model, 200 * 28 * 28)
tok = proc.tokenizer
tok.padding_side = "left"
sys0 = S.system_text({}, "qwen_default")
GR = None
if a.grammar:
    # 주의(2026-12-05): 문법 모듈 적재가 gt_v2_sensor_b2d/stats.json 의 ttc_gap_m 을 common_b2d 에 넣는다. 적재 전 프롬프트는
    #   "within Nonem" (P=3009) 로 서버(P=3012, "within 1.1m")와 달랐다 — 이전 ref_bf16 은 잘못된 프롬프트 기준.
    import answer_grammar as AG
    import answer_grammar_b2d as AGB
    from transformers import LogitsProcessorList
    GR = AGB.load(tok, AGB.MASK_FILE)
torch.cuda.synchronize()
load_s = time.time() - t0
w_gb = torch.cuda.memory_allocated() / 2**30

cap = {}
hook = model.model.layers[LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
meta = json.load(open(os.path.join(a.frames, "meta.json")))
rows = []
torch.cuda.reset_peak_memory_stats()
for k in range(min(a.n, len(meta))):
    d = os.path.join(a.frames, f"{k:03d}")
    imgs = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS] + \
           [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    prompt = proc.apply_chat_template(S.build_messages(sys0, text, 12), tokenize=False, add_generation_prompt=True)
    torch.cuda.synchronize(); tp = time.time()
    enc = proc(text=[prompt], images=imgs, return_tensors="pt", padding=True)
    enc = {kk: vv.to("cuda") for kk, vv in enc.items()}
    enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
    prep_s = time.time() - tp
    P = enc["input_ids"].shape[1]
    row = dict(k=k, P=P, prep_s=prep_s)
    with torch.no_grad():
        if v == "ctx":                                     # stage1 경로: 프롬프트만 18 층(그 뒤 층 생략은 저장소 FastEngine 이 함 — 여기선 전체 prefill 시간)
            torch.cuda.synchronize(); t = time.time()
            S.lm_forward(model, dict(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                     pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"]), "mrope")
            torch.cuda.synchronize()
            row["prefill_s"] = time.time() - t
            row["total_s"] = prep_s + row["prefill_s"]
        else:
            torch.cuda.synchronize(); t = time.time()
            gkw = dict(logits_processor=LogitsProcessorList([AG.make_logits_processor(GR, P, 1)])) if GR is not None else {}
            out = model.generate(**enc, do_sample=False, min_new_tokens=ANS, max_new_tokens=ANS, use_cache=True,
                                 pad_token_id=tok.pad_token_id, **gkw)
            torch.cuda.synchronize()
            row["gen_s"] = time.time() - t
            gen = out[:, P:]
            rp = os.path.join(a.out, REF, f"{k:03d}.pt")
            if v == "bf16":
                ref_ids = out.detach().cpu()
            else:
                ref = torch.load(rp)
                ref_ids = ref["ids"]
                row["tok_match"] = float((gen.cpu() == ref_ids[:, P:]).float().mean())
            # 강제 순전파(교사 은닉 = 학생 입력) — bf16 생성 열로
            full = ref_ids.to("cuda")
            torch.cuda.synchronize(); t = time.time()
            S.lm_forward(model, dict(input_ids=full, attention_mask=torch.ones_like(full), pixel_values=enc["pixel_values"],
                                     image_grid_thw=enc["image_grid_thw"]), "mrope")
            torch.cuda.synchronize()
            row["fwd2_s"] = time.time() - t
            H = cap["h"][0].float().cpu()
            if v == "bf16":
                torch.save(dict(ids=ref_ids, H=H.to(torch.bfloat16)), rp)
            else:
                H0 = ref["H"].float()
                cs = torch.nn.functional.cosine_similarity(H, H0, dim=-1)
                row["cos_ctx"], row["cos_ans"] = float(cs[:P].mean()), float(cs[P:].mean())
                row["cos_ans_min"] = float(cs[P:].min())
            row["total_s"] = prep_s + row["gen_s"] + row["fwd2_s"]
    rows.append(row)
    print(json.dumps(row), flush=True)

peak = torch.cuda.max_memory_allocated() / 2**30
st = rows[1:]
mean = lambda key: round(sum(r[key] for r in st) / len(st), 3) if key in st[0] else None  # noqa: E731
summ = dict(variant=v, load_s=round(load_s, 1), weights_GB=round(w_gb, 2), peak_GB=round(peak, 2), P=rows[0]["P"],
            prep_s=mean("prep_s"), prefill_s=mean("prefill_s"), gen_s=mean("gen_s"), fwd2_s=mean("fwd2_s"), total_s=mean("total_s"))
if summ["gen_s"]:
    summ["tok_per_s"] = round(ANS / summ["gen_s"], 1)
for key in ("tok_match", "cos_ctx", "cos_ans", "cos_ans_min"):
    if key in rows[0]:
        summ[key] = round(sum(r[key] for r in rows) / len(rows), 4)
print("SUMMARY", json.dumps(summ), flush=True)
json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, f"{v}{'_g' if a.grammar else ''}.json"), "w"), indent=1)
