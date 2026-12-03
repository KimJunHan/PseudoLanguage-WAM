# 수정(2026-12-03): v4H 학생 context 층 선택(사전 등록 docs/teacher_v4h_layer_select_prereg_20261203.md) — 새 파일.
"""fold B v4H 병합본 fp32 로 train.A 부분집합(장면 단위 fit 2,000 / held 1,000)의 접두 순전파(선택 A 와 같은 입력, 답 생성 없음)를
28 층까지 한 번 돌려 후보 층 {8,12,16,18,20,24,28}(layers[k-1] 출력, norm 전)의 현재 프레임 영상 토큰 3,072 개를 fp16 으로 저장.
출력: <out>/split.json, <out>/L<k>/<token>.pt (3072, 1536) fp16, <out>/rays/<token>.pt (3072, 6) fp32, <out>/_index/shard<k>of<N>.jsonl
사용: python tools/teacher_v4h/layer_sweep_extract.py --model_fp32 <merged_B_fp32> [--shard k/N] [--max_samples n] [--out ...]"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import extract_teacher_cache_v2 as X  # noqa: E402
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import sft_v4h as SH  # noqa: E402
import head_v4h as H  # noqa: E402
from extract_cache_v4h import STRIP, V4_DIR  # noqa: E402

LAYERS = (8, 12, 16, 18, 20, 24, 28)
OUT = "/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/v4h_layer_sweep"
SEED = 20261203
N_FIT, N_HELD = 2000, 1000


def make_split(items):
    by = {}
    for _, r in items:
        by.setdefault(r["scene_token"], []).append(r["token"])
    scenes = sorted(by)
    random.Random(SEED).shuffle(scenes)
    fit, held, sf, sh = [], [], [], []
    for s in scenes:
        if len(fit) < N_FIT:
            fit += by[s]; sf.append(s)
        elif len(held) < N_HELD:
            held += by[s]; sh.append(s)
        else:
            break
    return dict(seed=SEED, teacher="B", source_part="train.A", fit=fit, held=held, fit_scenes=sf, held_scenes=sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_fp32", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--max_vram_gb", type=float, default=24.0)
    ap.add_argument("--smoke_any_teacher", action="store_true", help="스모크 전용: fold 검사 생략(출력이 기본 경로면 거부)")
    a = ap.parse_args()
    out = Path(a.out)
    dev = S.require_gpu_env()
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    meta32 = S.load_meta(a.model_fp32)
    fdoc, _ = S.load_fold_split(S.FOLD_FILE)
    f_ = meta32.get("fold") or {}
    if a.smoke_any_teacher and Path(a.out).resolve() == Path(OUT).resolve():
        raise SystemExit("[거부] 스모크는 기본 출력 경로에 쓰지 않는다")
    if not a.smoke_any_teacher and (f_.get("fold") != "B" or f_.get("fold_sha256") != fdoc["sha256"] or meta32.get("pixels") != SV.PIXELS):
        raise SystemExit(f"[거부] fold B v4H 병합본이 아니다: {f_}")
    items, _, _ = X.assigned_records(Path(V4_DIR), S.FOLD_FILE, "B")
    items = [(p, {k: v for k, v in r.items() if k not in STRIP}) for p, r in items if p == "train.A"]
    sp = make_split(items)
    out.mkdir(parents=True, exist_ok=True)
    spath = out / "split.json"
    if spath.exists():
        if json.load(open(spath)) != sp:
            raise SystemExit("split.json 이 다시 만든 분할과 다르다")
    else:
        tmp = spath.with_name(f"split.json.tmp{os.getpid()}"); json.dump(sp, open(tmp, "w")); os.replace(tmp, spath)
    want = sp["fit"] + sp["held"]
    rec = {r["token"]: (p, r) for p, r in items}
    sk, sn = (int(x) for x in a.shard.split("/"))
    per = -(-len(want) // sn)
    mine = want[sk * per:(sk + 1) * per]
    if a.max_samples:
        mine = mine[:a.max_samples]
    idx = out / "_index" / f"shard{sk}of{sn}.jsonl"; idx.parent.mkdir(exist_ok=True)
    done_set = X.read_index(idx)
    todo = [t for t in mine if t not in done_set]
    print(f"[sweep] fit {len(sp['fit'])} held {len(sp['held'])} | 구간 {sk}/{sn} {len(mine)} 할 일 {len(todo)}", flush=True)

    proc = AutoProcessor.from_pretrained(a.model_fp32, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    tok = proc.tokenizer
    IMG = tok.convert_tokens_to_ids("<|image_pad|>")
    fm = Qwen2VLForConditionalGeneration.from_pretrained(a.model_fp32, torch_dtype=torch.float32, attn_implementation="sdpa")
    fm.model.layers = fm.model.layers[:max(LAYERS)]
    fm.lm_head = None
    fm.to(dev).eval()
    for p in fm.parameters():
        p.requires_grad_(False)
    cap = {}
    for k in LAYERS:
        fm.model.layers[k - 1].register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, o[0]))
    gt_all = SH.head_gt("train")
    for k in LAYERS:
        (out / f"L{k}").mkdir(exist_ok=True)
    (out / "rays").mkdir(exist_ok=True)
    sys0 = S.system_text(rec[want[0]][1], "data")

    def prep(t):
        r = rec[t][1]
        if S.system_text(r, "data") != sys0:
            raise RuntimeError(f"{t}: system 문장 다름")
        text = proc.apply_chat_template(S.build_messages(sys0, S.build_user_text(r), 12), tokenize=False, add_generation_prompt=True)
        return proc(text=[text], images=SV.load_images_v4(r), return_tensors="pt")

    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(2)
    futs = [pool.submit(prep, t) for t in todo[:2]]
    fidx = open(idx, "a"); t0 = time.time()
    for i, t in enumerate(todo):
        enc = futs[i].result(); futs[i] = None
        if i + 2 < len(todo):
            futs.append(pool.submit(prep, todo[i + 2]))
        b1 = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
            S.lm_forward(fm, b1, "mrope")
        for k in LAYERS:
            f = H.current_frame_feats(cap[k], b1["input_ids"], IMG)[0]
            if tuple(f.shape) != (H.N_TOK, 1536) or not bool(torch.isfinite(f).all()):
                raise FloatingPointError(f"{t} L{k}: {tuple(f.shape)} 비유한/모양 — 원인 진단 필요")
            if float(f.abs().max()) > 65000:
                raise FloatingPointError(f"{t} L{k}: |h| {float(f.abs().max()):.0f} > fp16 범위 — 저장 dtype 재검토 필요")
            X.atomic_torch_save(f.to("cpu", torch.float16).contiguous(), out / f"L{k}" / f"{t}.pt")
        rays = torch.from_numpy(SH.rays_for(rec[t][1], gt_all[t])).float()
        X.atomic_torch_save(rays, out / "rays" / f"{t}.pt")
        fidx.write(json.dumps(dict(token=t, split=("fit" if t in set(sp["fit"]) else "held"))) + "\n"); fidx.flush(); os.fsync(fidx.fileno())
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"  [{i + 1}/{len(todo)}] {el / (i + 1):.2f}s/표본 peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB ETA {(len(todo) - i - 1) * el / (i + 1) / 3600:.2f}h", flush=True)
    fidx.close(); pool.shutdown()
    print(f"DONE 구간 {sk}/{sn} {len(todo)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
