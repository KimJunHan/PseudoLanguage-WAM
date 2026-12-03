# 수정(2026-12-03): grpo_mfpcg.py(실행 중이라 무수정) 사본 — 다중 프레임 행의 표집 묶음 영상 자르기 버그 수정판.
# 수정(2026-12-02): 사용자 지시 "교사 3D 공간 인지 개선" — 새 파일. 검증 가능한 기하 보상 GRPO(MF-PCG 1F 교사, Qwen2-VL-2B).
"""시작점 = MF-PCG 1F SFT 파일럿(results/teacher_geom_accuracy_20261201/pilot_1F/train/final, LoRA r64) 을 원본 Qwen2-VL-2B 에 병합한 모델(= 기준 정책 π_ref).
그 위에 새 LoRA(r16·α32·언어 attn+mlp)를 GRPO 로 학습한다. 기준 로그확률 = 어댑터를 끈 같은 모델(disable_adapter).

한 step: 학습 행(카메라 영상 1 장 + 프롬프트, train.A − holdout.A, SFT 와 같은 행 풀) P 개 × 표본 G 개(온도 1.0) 생성 →
  보상 geo_reward.reward(F1@2m + 0.5·F1@1m − 0.5·형식 위반) → 묶음 안 표준화 이점 A = (R − 평균)/(표준편차 + 1e-4) →
  손실 = Σ_tok [ −A·log π + β·(exp(ref − log π) − (ref − log π) − 1) ] / (step 의 생성 토큰 수)  (정책 갱신 1 회 = on-policy, 비율 1).
이점이 0 인 묶음(모든 표본 같은 보상)은 기울기에 0 으로 기여한다(버리거나 다시 뽑지 않음).
fp32 전 구간·정확 SDPA(sft_common.exact_fp32_attention). 비유한 손실·기울기 → 즉시 중단(건너뛰지 않음).
선택 없음: 마지막 step(사전 등록 step 수)을 평가한다. 재개 가능(LoRA·옵티마이저·난수·행 순서).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/teacher_geom_pilot", "tools/teacher_world_model/wm_pilot", "tools/vla_teacher", "tools/teacher_spatial_improve"):
    sys.path.insert(0, str(ROOT / p))
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import BASE_QWEN, exact_fp32_attention, lora_target_regex  # noqa: E402
import geo_reward as GR  # noqa: E402

SFT_RUN = ROOT / "results/teacher_geom_accuracy_20261201/pilot_1F/train"
ROWS = ROOT / "results/teacher_geom_accuracy_20261201/mf_data/train_1F.jsonl"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sft_run", default=str(SFT_RUN))
    ap.add_argument("--rows", default=str(ROWS))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=4588)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


def build_policy(sft_run, r, alpha, dev):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    meta = json.load(open(Path(sft_run) / "train_meta.json"))
    if not (Path(sft_run) / "final/done.json").exists():
        raise RuntimeError(f"{sft_run}/final 미완료")
    px = meta["args"]["pixels"]
    proc = AutoProcessor.from_pretrained(meta["base"], min_pixels=px, max_pixels=px)
    m = Qwen2VLForConditionalGeneration.from_pretrained(meta["base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    m = PeftModel.from_pretrained(m, str(Path(sft_run) / "final")).merge_and_unload()   # π_ref = SFT 파일럿 그대로
    m.config.use_cache = False
    patch_per_image_visual(m)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, bias="none", target_modules=lora_target_regex("attn_mlp"))
    pm = get_peft_model(m, cfg)
    for n, p in pm.named_parameters():
        if p.requires_grad and "lora_" not in n:
            raise RuntimeError(f"예상 외 학습 파라미터 {n}")
    pm.to(dev)
    return pm, proc, meta


def prompt_text(proc, r):
    return proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(r["imgs"]) + [{"type": "text", "text": r["prompt"]}]}],
                                    tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def sample_batch(base, enc, max_new, stop_ids, temperature, gen):
    """gen_wm_fast.decode_batch 와 같은 끝난 행 제거 복호, argmax 대신 온도 표집."""
    from transformers import DynamicCache
    ids, am = enc["input_ids"], enc["attention_mask"]
    B, L = ids.shape
    emb = base.model.embed_tokens(ids)
    img = base.visual(enc["pixel_values"].type(base.visual.get_dtype()), grid_thw=enc["image_grid_thw"])
    m = ids == base.config.image_token_id
    if int(m.sum()) != img.shape[0]:
        raise ValueError("영상 토큰 수 불일치")
    emb = emb.masked_scatter(m.unsqueeze(-1).expand_as(emb), img.to(emb.dtype))
    pos, deltas = base.get_rope_index(ids, enc["image_grid_thw"], None, am)
    cache = DynamicCache()
    h = base.model(input_ids=None, inputs_embeds=emb, attention_mask=am, position_ids=pos, past_key_values=cache,
                   use_cache=True, return_dict=True, cache_position=torch.arange(L, device=ids.device)).last_hidden_state

    def draw(hl):
        lg = base.lm_head(hl).float() / temperature
        return torch.multinomial(torch.softmax(lg, -1), 1, generator=gen).view(-1)
    nxt = draw(h[:, -1])
    rows = list(range(B)); out = [[] for _ in range(B)]; stop = [None] * B
    stop_set = set(stop_ids); cur = L
    for _ in range(max_new):
        tok = nxt.tolist(); keep = []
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
        e = base.model.embed_tokens(nxt.view(-1, 1))
        h = base.model(input_ids=None, inputs_embeds=e, attention_mask=am, position_ids=p, past_key_values=cache,
                       use_cache=True, return_dict=True, cache_position=torch.tensor([cur], device=ids.device)).last_hidden_state
        nxt = draw(h[:, -1]); cur += 1
    return out, stop


def token_logp(base, batch):
    """train_wm_sft.forward_loss 와 같은 경로(오른쪽 채움)로 답 토큰 로그확률. 반환 (B, L-1) 과 마스크."""
    ids = batch["input_ids"]
    emb = base.model.embed_tokens(ids)
    img = base.visual(batch["pixel_values"].type(base.visual.get_dtype()), grid_thw=batch["image_grid_thw"])
    m = ids == base.config.image_token_id
    if int(m.sum()) != img.shape[0]:
        raise ValueError("영상 토큰 수 불일치")
    emb = emb.masked_scatter(m.unsqueeze(-1).expand_as(emb), img.to(emb.dtype))
    pos, _ = base.get_rope_index(ids, batch["image_grid_thw"], None, batch["attention_mask"])
    h = base.model(input_ids=None, inputs_embeds=emb, attention_mask=batch["attention_mask"], position_ids=pos,
                   use_cache=False, return_dict=True).last_hidden_state
    lab = batch["labels"][:, 1:]; mk = lab != -100
    lp = torch.zeros(lab.shape, device=ids.device, dtype=torch.float32)
    hs = h[:, :-1][mk]
    vals = []
    for s in range(0, hs.shape[0], 2048):   # 어휘 151k 로짓을 조각으로(메모리)
        lg = base.lm_head(hs[s:s + 2048]).float()
        vals.append(torch.log_softmax(lg, -1).gather(-1, lab[mk][s:s + 2048, None]).squeeze(-1))
    lp = lp.masked_scatter(mk, torch.cat(vals))
    return lp, mk


def make_train_batch(items, pad_id, dev):
    L = max(len(x["ids"]) for x in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long); lab = torch.full((len(items), L), -100, dtype=torch.long)
    am = torch.zeros((len(items), L), dtype=torch.long)
    for k, x in enumerate(items):
        n = len(x["ids"]); ids[k, :n] = x["ids"]; lab[k, x["n_prompt"]:n] = x["ids"][x["n_prompt"]:]; am[k, :n] = 1
    return dict(input_ids=ids.to(dev), labels=lab.to(dev), attention_mask=am.to(dev),
                pixel_values=torch.cat([x["pv"] for x in items]).to(dev), image_grid_thw=torch.cat([x["grid"] for x in items]).to(dev))


def main(argv=None):
    a = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", "1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 를 명시(GPU1 금지)")
    import pickle
    from PIL import Image
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    sdpa = exact_fp32_attention(torch.float32)
    pm, proc, sft_meta = build_policy(a.sft_run, a.r, a.alpha, dev)
    base = pm.get_base_model()
    tok = proc.tokenizer
    end_id = tok.convert_tokens_to_ids("<|im_end|>"); eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
    rows = [json.loads(l) for l in open(a.rows)]
    # 프로젝트 자체 생성 infos(pickle) — 신뢰 출처
    infos = {i["token"]: i for i in pickle.load(open(ROOT / "data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]}
    order = np.random.default_rng(a.seed).permutation(len(rows))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    step = 0
    if a.resume and (out / "latest/state.pt").exists():
        st = torch.load(out / "latest/state.pt", map_location="cpu", weights_only=False)   # 자체 저장 상태(신뢰 출처)
        set_peft_model_state_dict(pm, st["lora"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step = st["step"]; torch.set_rng_state(st["rng"]); gen.set_state(st["gen_rng"])
    meta = dict(args=vars(a), sdpa=sdpa, sft_run=str(a.sft_run), sft_base=sft_meta["base"], pixels=sft_meta["args"]["pixels"],
                reward=dict(w_f1_2=GR.W_F1_2, w_f1_1=GR.W_F1_1, w_fmt=GR.W_FMT, match="class-wise Hungarian BEV"),
                n_rows=len(rows), n_trainable=sum(p.numel() for p in params), resumed_from_step=step)
    json.dump(meta, open(out / ("train_meta.json" if step == 0 else f"train_meta_resume{step}.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    log = open(out / "train_log.jsonl", "a")
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.enable_input_require_grads()
    proc.tokenizer.padding_side = "left"
    t0 = time.time(); step0 = step
    while step < a.steps:
        ts = time.time()
        sel = [rows[order[(step * a.prompts + k) % len(rows)]] for k in range(a.prompts)]
        # ---- 표집(정책 = 현재 LoRA, 평가 모드)
        pm.eval()
        texts = [prompt_text(proc, r) for r in sel for _ in range(a.group)]
        # 수정(2026-12-03): 행마다 영상 수가 1 이 아닐 때(4F = 4 프레임) 텍스트 32 개와 영상 32 장을 같이 자르면 영상 수가 모자라 IndexError.
        #   → 영상을 행 단위 목록으로 두고, 텍스트 묶음과 같은 행들의 영상만 펼쳐 넘긴다(1F 에서는 종전과 같은 입력).
        imgs_row = [[Image.open(p).convert("RGB") for p in r["imgs"]] for r in sel for _ in range(a.group)]
        gens, stops = [], []
        for s in range(0, len(texts), 32):
            enc = proc(text=texts[s:s + 32], images=[im for row in imgs_row[s:s + 32] for im in row], return_tensors="pt", padding=True).to(dev)
            o, st_ = sample_batch(base, enc, a.max_new_tokens, [end_id, eot_id], a.temperature, gen)
            gens += o; stops += st_
        # ---- 보상
        R = np.zeros(len(gens)); det = []
        for k, (g, st_) in enumerate(zip(gens, stops)):
            r = sel[k // a.group]
            txt = tok.decode(g, skip_special_tokens=False)
            R[k], d = GR.reward(txt, st_ is None, infos[r["token"]], r["cam"]); det.append(d)
        Rg = R.reshape(a.prompts, a.group)
        A = ((Rg - Rg.mean(1, keepdims=True)) / (Rg.std(1, keepdims=True) + 1e-4)).reshape(-1)
        # ---- 정책 갱신(1 회)
        pm.train()
        enc1 = [proc(text=[prompt_text(proc, r)], images=[Image.open(p).convert("RGB") for p in r["imgs"]], return_tensors="pt") for r in sel]
        items = []
        for k, (g, st_) in enumerate(zip(gens, stops)):
            e = enc1[k // a.group]
            gi = torch.tensor(g + ([st_] if st_ is not None else []), dtype=torch.long)
            items.append(dict(ids=torch.cat([e["input_ids"][0], gi]), n_prompt=e["input_ids"].shape[1], pv=e["pixel_values"],
                              grid=e["image_grid_thw"], A=float(A[k])))
        n_tok = sum(len(x["ids"]) - x["n_prompt"] for x in items)
        opt.zero_grad(set_to_none=True)
        kl_sum, pg_sum = 0.0, 0.0
        for s in range(0, len(items), a.micro):
            chunk = items[s:s + a.micro]
            b = make_train_batch(chunk, tok.pad_token_id, dev)
            with torch.no_grad():
                with pm.disable_adapter():
                    ref, _ = token_logp(base, b)
            lp, mk = token_logp(base, b)
            Av = torch.tensor([x["A"] for x in chunk], device=dev)[:, None]
            dlt = (ref - lp)
            kl = torch.exp(dlt) - dlt - 1.0
            loss = ((-Av * lp + a.beta * kl) * mk).sum() / n_tok
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {step}: 비유한 손실")
            loss.backward()
            kl_sum += float((kl * mk).sum()); pg_sum += float((-Av * lp * mk).sum())
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        if not torch.isfinite(gn):
            raise FloatingPointError(f"step {step}: 비유한 기울기 노름")
        opt.step(); sched.step(); step += 1
        rec = dict(step=step, R=float(R.mean()), R_std_in_group=float(Rg.std(1).mean()), f1_2=float(np.mean([d["f1_2"] for d in det])),
                   f1_1=float(np.mean([d["f1_1"] for d in det])), fmt_bad=float(np.mean([d["fmt_bad"] for d in det])),
                   n_pred=float(np.mean([d["n_pred"] for d in det])), n_gt=float(np.mean([d["n_gt"] for d in det])),
                   zero_adv_groups=int((Rg.std(1) < 1e-9).sum()), gen_tok=n_tok / len(items), kl=kl_sum / n_tok, gnorm=float(gn),
                   lr=sched.get_last_lr()[0], s_step=time.time() - ts, s_avg=(time.time() - t0) / (step - step0),
                   mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, t=time.strftime("%m-%d %H:%M:%S"))
        log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            d = out / "latest"; d.mkdir(exist_ok=True)
            torch.save(dict(lora=get_peft_model_state_dict(pm), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            rng=torch.get_rng_state(), gen_rng=gen.get_state()), d / "state.pt.tmp")
            os.replace(d / "state.pt.tmp", d / "state.pt")
    pm.save_pretrained(out / "final")
    json.dump(dict(done=True, step=step, time=time.strftime("%F %T")), open(out / "final/done.json", "w"))
    print("완료", out / "final", flush=True)


if __name__ == "__main__":
    main()
