# 수정(2026-12-02): 새 파일 — GeoPE 교사 탐욕 생성(gen_wm_fast.decode_batch 그대로; 시각 순전파 뒤 어댑터 출력을 더하도록 visual 을 감쌈).
"""--geo_mode real: 그 영상의 기하 특징 / shuffle(교사 연결 대조 A2): 다른 장면 표본의 같은 카메라 특징
(짝 = E 표본을 sha1('tga20261201'+token) 순으로 i → i + n/2 이후 첫 다른 장면 — tga 섞기 규칙과 같은 형태).
출력 형식·재개 규칙 = gen_wm_fast."""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/teacher_geom_pilot", "tools/teacher_world_model/wm_pilot", "tools/vla_teacher", "tools/teacher_spatial_improve",
          "tools/teacher_geom_accuracy"):
    sys.path.insert(0, str(ROOT / p))
from pcg_model import patch_per_image_visual  # noqa: E402
from sft_common import exact_fp32_attention  # noqa: E402
from gen_wm_fast import decode_batch  # noqa: E402
import train_wm_sft_geo as TG  # noqa: E402


def shuffle_pairs(rows):
    import tga_common as G
    toks = sorted({r["token"] for r in rows}, key=G.sha1)
    scene = {r["token"]: r["scene"] for r in rows}
    n = len(toks); pair = {}
    for i, t in enumerate(toks):
        for k in range(n):
            u = toks[(i + n // 2 + k) % n]
            if scene[u] != scene[t]:
                pair[t] = u; break
        if t not in pair:
            raise RuntimeError(f"{t}: 다른 장면 짝 없음(장면이 하나뿐인 행 집합)")
    return pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", default=str(ROOT / "results/teacher_geom_accuracy_20261201/mf_data/eval_1F.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--geo_mode", choices=["real", "shuffle"], default="real")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=4588)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", "1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 명시(GPU1 금지)")
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    meta = json.load(open(Path(a.run) / "train_meta.json"))
    if not (Path(a.run) / "final/done.json").exists():
        raise RuntimeError("final 미완료")
    exact_fp32_attention(torch.float32)
    px = meta["args"]["pixels"]
    proc = AutoProcessor.from_pretrained(meta["base"], min_pixels=px, max_pixels=px); proc.tokenizer.padding_side = "left"
    model = Qwen2VLForConditionalGeneration.from_pretrained(meta["base"], torch_dtype=torch.float32, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(Path(a.run) / "final")).merge_and_unload()
    patch_per_image_visual(model)
    adapter = TG.GeoAdapter(model.config.hidden_size)
    adapter.load_state_dict(torch.load(Path(a.run) / "final/geo_adapter.pt", map_location="cpu", weights_only=True))
    model.to("cuda").eval(); adapter.to("cuda").eval()
    vis = model.visual; orig = vis.forward; cur = {}

    def fwd(self, hidden_states, grid_thw):
        return TG.add_geo(orig(hidden_states, grid_thw=grid_thw), cur["geo"], adapter)
    vis.forward = types.MethodType(fwd, vis)
    all_rows = [json.loads(l) for l in open(a.rows)]
    by_tc = {(r["token"], r["cam"]): r for r in all_rows}
    pair = shuffle_pairs(all_rows) if a.geo_mode == "shuffle" else None
    si, sn = map(int, a.shard.split("/")); rows = all_rows[si::sn]
    done = set()
    if Path(a.out).exists():
        good = []
        for x in (y for y in open(a.out).read().split("\n") if y.strip()):
            try:
                r = json.loads(x); good.append(x); done.add((r["token"], r["cam"]))
            except json.JSONDecodeError:
                print("잘린 줄 제거 후 재개", flush=True)
        open(a.out, "w").write("\n".join(good) + ("\n" if good else ""))
    todo = [r for r in rows if (r["token"], r["cam"]) not in done]
    end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>"); eot_id = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    f = open(a.out, "a"); t0 = time.time(); n = 0
    with torch.no_grad():
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            src = [r if pair is None else by_tc[(pair[r["token"]], r["cam"])] for r in chunk]
            cur["geo"] = torch.from_numpy(np.concatenate([np.load(TG.geo_path(s["imgs"][-1], s["cam"])) for s in src])).cuda()
            texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(r["imgs"]) + [{"type": "text", "text": r["prompt"]}]}],
                                              tokenize=False, add_generation_prompt=True) for r in chunk]
            imgs = [Image.open(p).convert("RGB") for r in chunk for p in r["imgs"]]
            enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
            outs, stops = decode_batch(model, enc, a.max_new_tokens, [end_id, eot_id])
            for r, ids, st in zip(chunk, outs, stops):
                f.write(json.dumps(dict(token=r["token"], cam=r["cam"], gen_text=proc.tokenizer.decode(ids, skip_special_tokens=False),
                                        n_new=len(ids), hit_max=st is None,
                                        stop=None if st is None else ("im_end" if st == end_id else "endoftext"))) + "\n")
            f.flush(); n += len(chunk)
            print(f"[{time.strftime('%H:%M:%S')}] {len(done) + n}/{len(rows)} {(time.time() - t0) / n:.3f} s/행", flush=True)
    print("생성 끝", flush=True)


if __name__ == "__main__":
    main()
