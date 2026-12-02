# 수정(2026-12-02): 사용자 지시 "교사 3D 공간 인지 개선(기하 위치 부호화)" — 새 파일(tools/teacher_world_model/wm_pilot/train_wm_sft.py 를
#   import 해 그대로 쓰고, 시각 토큰에 기하 어댑터 출력을 더하는 부분만 추가). 원본 무수정.
"""MF-PCG 1F SFT 파일럿과 **같은 자료·같은 조리법**(fp32·정확 SDPA·LoRA r64/α128·lr 2e-4·배치 8×2·1 에폭·seed 0·final 고정) +
GeoPE 어댑터: 병합 시각 토큰마다 기하 특징 8 개(precompute_geo.py: 광선 방향 3·지면 교차 거리·교차 여부·단안 log 깊이 중앙/최소/최대)
→ 푸리에 부호화(주파수 6) → MLP(→512→1536, 마지막 층 0 초기화) 를 시각 토큰 임베딩에 더한다(SD-VLM 의 깊이 PE·LLaVA-3D 3D 패치 방식).
0 초기화라 step 0 출력 = 원본과 같다. 어댑터는 LoRA 와 같은 lr·옵티마이저로 학습.
--geo_mode: real(기본) | shuffle(평가 대조: 다른 장면 같은 카메라 특징) — 학습은 real 만."""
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
for p in ("tools/teacher_geom_pilot", "tools/teacher_world_model/wm_pilot", "tools/vla_teacher"):
    sys.path.insert(0, str(ROOT / p))
import train_wm_sft as BASE  # noqa: E402  (DS·collate·parse_args 재사용)
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import exact_fp32_attention, lora_target_regex  # noqa: E402

GEO_DIR = Path(os.environ.get("TSI_GEO_DIR", str(ROOT / "results/teacher_spatial_improve_20261202/geo_feats")))  # 스모크용 환경변수만 허용
N_FEAT, N_FREQ = 8, 6


def geo_path(img, cam):
    return GEO_DIR / cam / (Path(img).stem + ".npy")


class GeoAdapter(torch.nn.Module):
    def __init__(self, d_model=1536, hidden=512):
        super().__init__()
        self.register_buffer("freq", (2.0 ** torch.arange(N_FREQ)).float() * math.pi / 8.0)
        din = N_FEAT * (1 + 2 * N_FREQ)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(din, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, d_model))
        torch.nn.init.zeros_(self.mlp[2].weight); torch.nn.init.zeros_(self.mlp[2].bias)

    def forward(self, g):                      # g (N, 8)
        x = g[:, :, None] * self.freq           # (N, 8, F)
        e = torch.cat([g, torch.sin(x).flatten(1), torch.cos(x).flatten(1)], 1)
        return self.mlp(e)


class GeoDS(BASE.DS):
    def __getitem__(self, i):
        d = super().__getitem__(i)
        r = self.rows[i]
        g = np.load(geo_path(r["imgs"][-1], r["cam"]))
        n = int(d["image_grid_thw"][0].prod()) // 4
        if g.shape != (n, N_FEAT):
            raise ValueError(f"기하 특징 모양 {g.shape} != ({n}, {N_FEAT})")
        d["geo"] = torch.from_numpy(g)
        return d


def collate(items, pad_id):
    b = BASE.collate(items, pad_id)
    b["geo"] = torch.cat([x["geo"] for x in items])
    return b


def add_geo(img, geo, adapter):
    if img.shape[0] != geo.shape[0]:
        raise ValueError(f"시각 토큰 {img.shape[0]} != 기하 특징 {geo.shape[0]}")
    return img + adapter(geo.to(img.dtype))


def forward_loss(pm, adapter, batch):
    base = pm.get_base_model()
    ids = batch["input_ids"]
    emb = base.model.embed_tokens(ids)
    img = base.visual(batch["pixel_values"].type(base.visual.get_dtype()), grid_thw=batch["image_grid_thw"])
    img = add_geo(img, batch["geo"], adapter)
    m = ids == base.config.image_token_id
    if int(m.sum()) != img.shape[0]:
        raise ValueError("영상 토큰 수 불일치")
    emb = emb.masked_scatter(m.unsqueeze(-1).expand_as(emb), img.to(emb.dtype))
    pos, _ = base.get_rope_index(ids, batch["image_grid_thw"], None, batch["attention_mask"])
    h = base.model(input_ids=None, inputs_embeds=emb, attention_mask=batch["attention_mask"], position_ids=pos,
                   use_cache=False, return_dict=True).last_hidden_state
    lab = batch["labels"][:, 1:]; mk = lab != -100
    logits = base.lm_head(h[:, :-1][mk]).float(); tgt = lab[mk]
    ce = torch.nn.functional.cross_entropy(logits, tgt)
    with torch.no_grad():
        acc = (logits.argmax(-1) == tgt).float().mean().item()
    return ce, int(mk.sum()), acc


def main(argv=None):
    a = BASE.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", "1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 명시(GPU1 금지)")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict
    dev = torch.device("cuda")
    sdpa = exact_fp32_attention(torch.float32)
    rows = [json.loads(l) for l in open(ROOT / a.data)]
    proc = AutoProcessor.from_pretrained(a.base, min_pixels=a.pixels, max_pixels=a.pixels)
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.base, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    patch_per_image_visual(model)
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", target_modules=lora_target_regex("attn_mlp"))
    pm = get_peft_model(model, cfg)
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.enable_input_require_grads()
    pm.to(dev)
    adapter = GeoAdapter(model.config.hidden_size).to(dev)
    ds = GeoDS(rows, proc)
    g = torch.Generator(); g.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, generator=g, num_workers=a.workers,
                                     collate_fn=lambda x: collate(x, proc.tokenizer.pad_token_id), drop_last=True,
                                     persistent_workers=a.workers > 0)
    steps_per_epoch = len(dl) // a.accum
    total_sched = int(math.ceil(steps_per_epoch * a.epochs)); total = min(total_sched, a.max_steps) if a.max_steps else total_sched
    params = [p for p in pm.parameters() if p.requires_grad] + list(adapter.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    wu = max(1, int(a.warmup * total_sched))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - wu) / max(1, total_sched - wu)))))
    step, epoch, bie = 0, 0, 0
    if a.resume and (out / "latest/state.pt").exists():
        st = torch.load(out / "latest/state.pt", map_location="cpu", weights_only=False)   # 자체 저장 상태(신뢰 출처)
        set_peft_model_state_dict(pm, st["lora"]); adapter.load_state_dict(st["adapter"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); step, epoch, bie = st["step"], st["epoch"], st["bie"]
    meta = dict(args=vars(a), sdpa=sdpa, n_rows=len(rows), steps_per_epoch=steps_per_epoch, total_steps=total, base=str(a.base),
                geo=dict(dir=str(GEO_DIR), n_feat=N_FEAT, n_freq=N_FREQ, hidden=512, zero_init=True,
                         n_adapter=sum(p.numel() for p in adapter.parameters())), resumed_from_step=step)
    json.dump(meta, open(out / ("train_meta.json" if step == 0 else f"train_meta_resume{step}.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    log = open(out / "train_log.jsonl", "a")
    pm.train(); adapter.train()

    def new_epoch_iter(ep):
        g.manual_seed(a.seed + ep)
        return iter(dl)
    it = new_epoch_iter(epoch)
    for _ in range(bie):
        next(it)
    if a.resume and step > 0:
        torch.set_rng_state(st["rng"]); torch.cuda.set_rng_state(st["cuda_rng"])
    t0 = time.time(); step0 = step; acc_l = acc_n = acc_a = 0.0
    while step < total:
        opt.zero_grad(set_to_none=True)
        parts = []
        for _ in range(a.accum):
            try:
                b = next(it)
            except StopIteration:
                epoch += 1; bie = 0; it = new_epoch_iter(epoch); b = next(it)
            bie += 1
            parts.append({k: v.to(dev, non_blocking=True) for k, v in b.items()})
        for b in parts:
            loss, n, acc = forward_loss(pm, adapter, b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {step}: 비유한 손실")
            (loss / len(parts)).backward()
            acc_l += loss.item(); acc_n += 1; acc_a += acc
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        if not torch.isfinite(gn):
            raise FloatingPointError(f"step {step}: 비유한 기울기 노름")
        opt.step(); sched.step(); step += 1
        if step % a.log_every == 0 or step == total:
            rec = dict(step=step, total=total, loss=acc_l / acc_n, acc=acc_a / acc_n, gnorm=float(gn), lr=sched.get_last_lr()[0],
                       adapter_out_w=float(adapter.mlp[2].weight.norm()), s_per_step=(time.time() - t0) / max(1, step - step0),
                       mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, t=time.strftime("%m-%d %H:%M:%S"))
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            acc_l = acc_n = acc_a = 0.0
        if step % a.save_every == 0 or step == total:
            d = out / "latest"; d.mkdir(exist_ok=True)
            torch.save(dict(lora=get_peft_model_state_dict(pm), adapter=adapter.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, epoch=epoch, bie=bie, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), d / "state.pt.tmp")
            os.replace(d / "state.pt.tmp", d / "state.pt")
    pm.save_pretrained(out / "final"); proc.save_pretrained(out / "final")
    torch.save(adapter.state_dict(), out / "final/geo_adapter.pt")
    json.dump(dict(done=True, step=step, time=time.strftime("%F %T")), open(out / "final/done.json", "w"))
    print("완료", flush=True)


if __name__ == "__main__":
    main()
