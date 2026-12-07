# fast_engine 시험: (a) 직접 토큰화 = Qwen2VLProcessor 결과, (b) 시각 재사용 경로 = 재사용 없는 경로(비트 동일), (c) HF 문법 기준(ref_bf16_g) 대비 충실도·시간.
#   직전 호출을 흉내: 프레임마다 먼저 직전 6 장만 엔진 캐시에 넣고(시간 제외) 12 장 호출 시간을 잰다(실제 0.5 s 주기 호출과 같은 상황).
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 .venvs/teacher/bin/python rl/teacher_lite/bench_engine.py [--compile]
import argparse
import json
import os
import sys
import time

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH  # noqa: E402

B = SH.install(2040)
import answer_grammar_b2d as AGB  # noqa: E402
import sft_common as S  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration  # noqa: E402

from fast_engine import ANS, FastTeacherEngine  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--ref", default="/workspace/sv/rl/teacher_lite/results_g/ref_bf16_g")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results_g")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--compile", action="store_true")
a = ap.parse_args()
torch.set_float32_matmul_precision("highest")

model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
proc = S.make_processor(a.model, 200 * 28 * 28)
G = AGB.load(proc.tokenizer, AGB.MASK_FILE)
sys0 = S.system_text({}, "qwen_default")
eng = FastTeacherEngine(model, proc, G, compile=a.compile)

meta = json.load(open(os.path.join(a.frames, "meta.json")))
rows = []
for k in range(min(a.n, len(meta))):
    d = os.path.join(a.frames, f"{k:03d}")
    prev = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS]
    cur = [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    prompt = proc.apply_chat_template(S.build_messages(sys0, text, 12), tokenize=False, add_generation_prompt=True)
    if k == 0:                                                   # (a) 직접 토큰화 검사
        enc = proc(text=[prompt], images=prev + cur, return_tensors="pt")
        feats, grids = eng.vision(prev + cur, reuse=False)
        ids = eng.input_ids(prompt, grids)
        assert torch.equal(ids.cpu(), enc["input_ids"]), "직접 토큰화 ≠ 프로세서"
        assert torch.equal(grids.cpu(), enc["image_grid_thw"]), "grid 불일치"
        # 시각 특징: 프로세서 일괄 전처리 + 원래 시각 forward(1 장씩, patch_visual_per_image 와 같음) ↔ 엔진(스레드 전처리 + 그래프)
        with torch.no_grad():
            pv = enc["pixel_values"].to("cuda", torch.bfloat16)
            g = enc["image_grid_thw"].to("cuda")
            sz = [int(t * h * w) for t, h, w in g.tolist()]
            f_ref = torch.cat([eng.vis_fwd(p, grid_thw=gg[None]) for p, gg in zip(pv.split(sz), g)], 0)
        print(f"[check] input_ids·grid = 프로세서 결과, 시각 특징 비트 동일 {torch.equal(f_ref, feats)} "
              f"(최대 차 {float((f_ref.float() - feats.float()).abs().max()):.3g})", flush=True)
    eng.vcache.clear()
    r0 = eng.run(prev + cur, prompt, reuse=False)                # 재사용 없음(전처리·인코딩 12 장)
    g0, H0 = r0["gen"], r0["H"].clone()
    eng.vcache.clear()
    eng.vision(prev, reuse=True)                                 # 직전 호출 흉내: 직전 6 장이 캐시에
    r1 = eng.run(prev + cur, prompt, reuse=True)
    row = dict(k=k, P=r1["P"], same_gen=(r1["gen"] == g0), same_H=bool(torch.equal(r1["H"], H0)),
               noreuse_total=round(r0["total_s"], 3), noreuse_vis=round(r0["vis_s"], 3),
               **{kk: round(r1[kk], 3) for kk in ("vis_s", "prefill_s", "decode_s", "total_s")}, n_chunks=r1["n_chunks"])
    rp = os.path.join(a.ref, f"{k:03d}.pt")
    if os.path.exists(rp):
        ref = torch.load(rp, weights_only=False)
        assert ref["ids"].shape[1] == r1["P"] + ANS, f"기준 길이 {ref['ids'].shape[1]} != {r1['P']}+{ANS}"
        assert torch.equal(ref["ids"][0, :r1["P"]], r1["ids"][:r1["P"]].cpu()), "프롬프트 토큰 ≠ 기준"
        g_t, r_ids = torch.tensor(r1["gen"]), ref["ids"][0, -ANS:]
        row["tok_match"] = float((g_t == r_ids).float().mean())
        mm = (g_t != r_ids).nonzero()
        row["first_diff"] = int(mm[0]) if len(mm) else ANS
        cs = torch.nn.functional.cosine_similarity(r1["H"].float().cpu(), ref["H"].float(), dim=-1)
        P = r1["P"]
        row["cos_ctx"], row["cos_ans"] = float(cs[:P].mean()), float(cs[P:].mean())
    rows.append(row)
    print(json.dumps(row), flush=True)

st = rows[1:] if len(rows) > 1 else rows
summ = dict(variant="engine" + ("_compile" if a.compile else ""), peak_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            **{kk: round(sum(r[kk] for r in st) / len(st), 3) for kk in ("noreuse_total", "noreuse_vis", "vis_s", "prefill_s", "decode_s", "total_s")},
            **{kk: round(sum(r[kk] for r in rows) / len(rows), 4) for kk in ("tok_match", "cos_ctx", "cos_ans") if kk in rows[0]},
            reuse_exact=all(r["same_gen"] and r["same_H"] for r in rows), stats=dict(eng.stats))
print("SUMMARY", json.dumps(summ), flush=True)
json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, summ["variant"] + ".json"), "w"), indent=1)
