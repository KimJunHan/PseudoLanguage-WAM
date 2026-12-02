# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. PCG 교사 생성(fp32, 탐욕 복호, 왼쪽 채움 배치).
"""학습된 LoRA(train_pcg_sft.py 의 <run>/final)를 base 에 합쳐 평가 목록(eval_trainsubB.jsonl) 의 (표본, 캠)마다 답을 생성한다.
출력 jsonl: {token, cam, gen_text, n_new, hit_max}. hit_max = max_new_tokens 에 닿아 끝나지 않음(평가에서 보고).
이미 쓴 (token, cam) 은 이어 쓰기(중단 재개) — 같은 입력·같은 탐욕 복호라 결과 동일.
비용 기록: <out>.cost.json (s/표본, 최대 GB, 은닉 차원)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import pcg_common as P  # noqa: E402
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import exact_fp32_attention  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="train_pcg_sft.py 출력 폴더(final/ 와 train_meta.json)")
    ap.add_argument("--rows", default="results/teacher_geom_pilot_20261125/data/eval_trainsubB.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n — 평가 행을 (token, cam) 순서대로 n 등분한 i 번째(GPU 둘로 나눌 때)")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--max_new_tokens", type=int, default=2600)
    ap.add_argument("--limit", type=int, default=0, help="스모크용(0 = 전부)")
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
    base_path, pixels = meta["base"], meta["args"]["pixels"]
    proc = AutoProcessor.from_pretrained(base_path, min_pixels=pixels, max_pixels=pixels)
    proc.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(base_path, torch_dtype=torch.float32, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(Path(a.run) / "final")).merge_and_unload()
    patch_per_image_visual(model)   # 수정(2026-11-25): 영상 단위 시각 순전파 — 배치 밀집 블록 마스크 OOM 의 근본 수정(pcg_model)
    model.to("cuda").eval()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "{PROMPT}"}]}]
    tmpl = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    rows = [json.loads(l) for l in open(ROOT / a.rows)]
    si, sn = map(int, a.shard.split("/"))
    rows = rows[si::sn]
    if a.limit:
        rows = rows[:a.limit]
    done = set()
    if Path(a.out).exists():
        for l in open(a.out):
            r = json.loads(l); done.add((r["token"], r["cam"]))
    todo = [r for r in rows if (r["token"], r["cam"]) not in done]
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    eot_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")   # 수정(2026-11-25, 검토 반영): Qwen 기본 종료 목록 둘 다
    f = open(a.out, "a")
    t0 = time.time(); n_done = 0
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        texts = [tmpl.replace("{PROMPT}", P.PROMPT.format(cam=P.CAM_TEXT[r["cam"]])) for r in chunk]
        imgs = [Image.open(r["img"]).convert("RGB") for r in chunk]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, eos_token_id=[end_id, eot_id],
                                 pad_token_id=proc.tokenizer.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for r, ids in zip(chunk, new.tolist()):
            stops = [k for k, t in enumerate(ids) if t in (end_id, eot_id)]
            hit = not stops
            stop_tok = None if hit else ("im_end" if ids[stops[0]] == end_id else "endoftext")
            ids = ids[:stops[0]] if stops else ids
            txt = proc.tokenizer.decode(ids, skip_special_tokens=False)
            f.write(json.dumps(dict(token=r["token"], cam=r["cam"], gen_text=txt, n_new=len(ids), hit_max=hit,
                                    stop=stop_tok)) + "\n")
        f.flush(); n_done += len(chunk)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {len(done) + n_done}/{len(rows)}  {el / n_done:.3f} s/캠영상  "
              f"남은 {(len(todo) - n_done) * el / n_done / 3600:.2f} h", flush=True)
    cost = dict(s_per_cam_image=(time.time() - t0) / max(n_done, 1), s_per_sample_6cam=6 * (time.time() - t0) / max(n_done, 1),
                peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, hidden_dim=model.config.hidden_size,
                n_layers=model.config.num_hidden_layers, batch=a.batch, sdpa=sdpa, n=n_done)
    json.dump(cost, open(str(a.out) + ".cost.json", "w"), indent=1)
    print(json.dumps(cost), flush=True)


if __name__ == "__main__":
    main()
