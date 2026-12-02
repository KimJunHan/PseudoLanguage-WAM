# 수정(2026-11-26): tools/teacher_geom_pilot/train_pcg_sft.py 의 사본 — PCG v2 형식(pcg_common_v2)·v2 자료 경로만 바꿈(그 밖 동일). 원본은 건드리지 않음.
# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. PCG 교사 LoRA SFT(fp32, 단일 GPU).
"""Qwen2-VL-2B-Instruct(ckpts/qwen2-vl-2b) 에서 시작해, 카메라 한 장 + 지시문 → PCG 답(pcg_common 형식) 을 학습한다.
- fp32 전 구간. SDPA 는 math 커널 고정 + float64 자기검사(sft_common.exact_fp32_attention — 이전 SFT 발산의 근본 원인 수정 그대로).
- LoRA: 언어 모델 attn+mlp(--r), 선택적으로 시각 인코더 블록(--vision_r > 0; qkv·proj·fc1·fc2). 새 토큰 없음(Qwen 접지 토큰 그대로).
- 손실 = 답 토큰(+<|im_end|>) CE 평균. 비유한 손실·기울기 → FloatingPointError 로 즉시 중단(건너뛰지 않음).
- 선택 없음: 마지막 체크포인트를 평가(사전 등록).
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

ROOT = Path(__file__).resolve().parents[3]  # 수정: 사본 위치가 한 단계 깊음
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common_v2 as P  # noqa: E402  # 수정(2026-11-26): v2 형식(개수 먼저·u 순서)
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import BASE_QWEN, exact_fp32_attention, lora_target_regex  # noqa: E402

VISION_RE = r"visual\.blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/teacher2b_geom_20261126/pcgv2/data/train_foldA.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE_QWEN)
    ap.add_argument("--pixels", type=int, default=448 * 812)
    ap.add_argument("--sample_stride", type=int, default=1, help="학습 표본(6 캠 묶음) 간격 — 표본 단위로 고른다")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--vision_r", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="스모크용(0 = 스케줄 전체)")
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, proc):
        self.rows, self.proc = rows, proc
        self.tok = proc.tokenizer
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "{PROMPT}"}]}]
        self.tmpl = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        r = self.rows[i]
        text = self.tmpl.replace("{PROMPT}", P.PROMPT.format(cam=P.CAM_TEXT[r["cam"]]))
        img = Image.open(r["img"]).convert("RGB")
        enc = self.proc(text=[text], images=[img], return_tensors="pt")
        ans = self.tok(r["answer"] + "<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        ids = torch.cat([enc["input_ids"][0], ans])
        lab = torch.cat([torch.full_like(enc["input_ids"][0], -100), ans])
        return dict(input_ids=ids, labels=lab, pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"])


def collate(items, pad_id):
    L = max(len(x["input_ids"]) for x in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long); lab = torch.full((len(items), L), -100, dtype=torch.long)
    am = torch.zeros((len(items), L), dtype=torch.long)
    for k, x in enumerate(items):
        n = len(x["input_ids"]); ids[k, :n] = x["input_ids"]; lab[k, :n] = x["labels"]; am[k, :n] = 1
    return dict(input_ids=ids, labels=lab, attention_mask=am, pixel_values=torch.cat([x["pixel_values"] for x in items]),
                image_grid_thw=torch.cat([x["image_grid_thw"] for x in items]))


def forward_loss(pm, batch):
    base = pm.get_base_model()
    ids = batch["input_ids"]
    emb = base.model.embed_tokens(ids)
    pv = batch["pixel_values"].type(base.visual.get_dtype())
    img = base.visual(pv, grid_thw=batch["image_grid_thw"])
    m = ids == base.config.image_token_id
    if int(m.sum()) != img.shape[0]:
        raise ValueError(f"영상 토큰 {int(m.sum())} != 영상 특징 {img.shape[0]}")
    emb = emb.masked_scatter(m.unsqueeze(-1).expand_as(emb), img.to(emb.dtype))
    pos, _ = base.get_rope_index(ids, batch["image_grid_thw"], None, batch["attention_mask"])
    h = base.model(input_ids=None, inputs_embeds=emb, attention_mask=batch["attention_mask"], position_ids=pos,
                   use_cache=False, return_dict=True).last_hidden_state
    lab = batch["labels"][:, 1:]; mk = lab != -100
    logits = base.lm_head(h[:, :-1][mk]).float()
    tgt = lab[mk]
    ce = torch.nn.functional.cross_entropy(logits, tgt)
    with torch.no_grad():
        acc = (logits.argmax(-1) == tgt).float().mean().item()
    return ce, int(mk.sum()), acc


def main(argv=None):
    a = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, ""):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 를 명시할 것(GPU3)")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict
    dev = torch.device("cuda")
    sdpa = exact_fp32_attention(torch.float32)
    rows = [json.loads(l) for l in open(ROOT / a.data)]
    toks = sorted({r["token"] for r in rows})
    keep = set(toks[::a.sample_stride])
    rows = [r for r in rows if r["token"] in keep]
    proc = AutoProcessor.from_pretrained(a.base, min_pixels=a.pixels, max_pixels=a.pixels)
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.base, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    patch_per_image_visual(model)   # 수정(2026-11-25): 영상 단위 시각 순전파(pcg_model 참고)
    tgt = lora_target_regex("attn_mlp")
    if a.vision_r > 0:
        # 시각 LoRA 는 같은 LoraConfig 안에서 rank_pattern 으로 rank 를 따로 준다
        tgt = f"({tgt})|({VISION_RE})"
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", target_modules=tgt,
                     rank_pattern={r"visual.*": a.vision_r} if a.vision_r > 0 else {},
                     alpha_pattern={r"visual.*": 2 * a.vision_r} if a.vision_r > 0 else {})
    pm = get_peft_model(model, cfg)
    for n, p in pm.named_parameters():
        if p.requires_grad and "lora_" not in n:
            raise RuntimeError(f"예상 외 학습 파라미터 {n}")
    n_tr = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.enable_input_require_grads()
    pm.to(dev)
    ds = DS(rows, proc)
    g = torch.Generator(); g.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, generator=g, num_workers=a.workers,
                                     collate_fn=lambda x: collate(x, proc.tokenizer.pad_token_id), drop_last=True,
                                     persistent_workers=a.workers > 0)
    steps_per_epoch = len(dl) // a.accum
    total = int(math.ceil(steps_per_epoch * a.epochs))
    if a.max_steps:
        total_sched = total; total = min(total, a.max_steps)
    else:
        total_sched = total
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    wu = max(1, int(a.warmup * total_sched))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - wu) / max(1, total_sched - wu)))))
    # 수정(2026-11-25, 검토 반영): 재개 = 에폭마다 seed+epoch 로 순서를 다시 만들고, 저장한 (epoch, 에폭 안 배치 수) 만큼 같은 순서에서
    #   넘긴 뒤 같은 step 에서 이어 간다(옵티마이저 step 손실·데이터 순서 변경 없음). CPU·CUDA 난수 상태도 복원(LoRA dropout).
    step, epoch, bie = 0, 0, 0
    if a.resume and (out / "latest/state.pt").exists():
        st = torch.load(out / "latest/state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(pm, st["lora"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, epoch, bie = st["step"], st["epoch"], st["bie"]
        if bie != (step * a.accum) - epoch * len(dl) and not (bie == 0 and step * a.accum == epoch * len(dl)):
            raise RuntimeError(f"재개 상태 불일치 step={step} epoch={epoch} bie={bie} len(dl)={len(dl)}")
    meta = dict(args=vars(a), sdpa=sdpa, n_rows=len(rows), n_samples=len(keep), n_trainable=n_tr, steps_per_epoch=steps_per_epoch,
                total_steps=total, total_sched=total_sched, base=str(a.base), prompt=P.PROMPT, resumed_from_step=step)
    json.dump(meta, open(out / ("train_meta.json" if step == 0 else f"train_meta_resume{step}.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    log = open(out / "train_log.jsonl", "a")
    pm.train()

    def new_epoch_iter(ep):
        g.manual_seed(a.seed + ep)
        return iter(dl)
    it = new_epoch_iter(epoch)
    for _ in range(bie):
        next(it)
    if a.resume and step > 0:
        st_rng = torch.load(out / "latest/state.pt", map_location="cpu", weights_only=False)
        torch.set_rng_state(st_rng["rng"]); torch.cuda.set_rng_state(st_rng["cuda_rng"])
    t0 = time.time(); step0 = step; seen = 0
    acc_l, acc_n, acc_a = 0.0, 0, 0.0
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
            loss, n, acc = forward_loss(pm, b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {step}: 비유한 손실 {loss.item()}")
            (loss / len(parts)).backward()
            acc_l += loss.item(); acc_n += 1; acc_a += acc; seen += b["input_ids"].shape[0]
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        if not torch.isfinite(gn):
            raise FloatingPointError(f"step {step}: 비유한 기울기 노름 {gn.item()}")
        opt.step(); sched.step(); step += 1
        if step % a.log_every == 0 or step == total:
            el = time.time() - t0
            rec = dict(step=step, total=total, epoch=epoch, loss=acc_l / acc_n, acc=acc_a / acc_n, gnorm=float(gn),
                       lr=sched.get_last_lr()[0], s_per_step=el / max(1, step - step0), seen=seen,
                       mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, t=time.strftime("%H:%M:%S"))
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            acc_l, acc_n, acc_a = 0.0, 0, 0.0
        if step % a.save_every == 0 or step == total:
            d = out / "latest"; d.mkdir(exist_ok=True)
            torch.save(dict(lora=get_peft_model_state_dict(pm), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            epoch=epoch, bie=bie, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                       d / "state.pt.tmp")
            os.replace(d / "state.pt.tmp", d / "state.pt")
    pm.save_pretrained(out / "final")
    proc.save_pretrained(out / "final")
    json.dump(dict(done=True, step=step, time=time.strftime("%F %T")), open(out / "final/done.json", "w"))
    print("완료", out / "final", flush=True)


if __name__ == "__main__":
    main()
