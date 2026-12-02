# 수정(2026-12-01): 사용자 지시 "1 단계 — 현 교사 다중 표본 합의(재학습 없음)" — 새 파일(GPU 생성). 기존 교사·캐시는 읽기만.
"""현 교사 A(merged_foldA_qa, train.B 를 학습하지 않음)로 S·E 표본마다 답 N 개를 표집한다.
입력·프롬프트·문법 제약·정밀도는 캐시 생성(extract_teacher_cache_v2.py)과 같다: system(meta) + 이전·현재 12 장 + user 텍스트(드롭 없음),
bf16, sdpa, 영상 단위 시각 순전파, 문법 제약(answer_grammar) 547 토큰 고정. 다른 것은 do_sample=True, temperature(사전 고정 1.0), top_k=0, top_p=1.
난수: 배치마다 torch.manual_seed(seed + 배치 번호) — 재현 가능. 출력 jsonl 한 줄 = {token, k, gen_text, parse_ok}.
--greedy_check K: 처음 K 표본을 탐욕으로 다시 생성해 캐시 색인의 gen_text 와 문자열 일치율을 기록(같은 수치 경로 점검).
재개: 출력에 (token) 의 N 줄이 모두 있으면 건너뜀. 잘린 마지막 줄은 지우고 이어 감."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
sys.path.insert(0, str(ROOT / "tools/teacher_geom_accuracy"))
import answer_grammar as AG  # noqa: E402
import common_v2 as C2  # noqa: E402
from extract_teacher_cache_v2 import patch_visual_per_image, strip_gt  # noqa: E402
from sft_common import (build_messages, build_user_text, exact_fp32_attention, load_images, load_meta, make_processor,  # noqa: E402
                        resolve_data_dir, system_text)

TEACHER = "/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_foldA_qa"


def load_records(tokens):
    tokens = set(tokens); out = {}
    with open(ROOT / "data/vla_teacher/v2/teacher_gt_train.jsonl") as f:
        for line in f:
            k = line.find('"token": "'); t = line[k + 10:k + 42]
            if t in tokens:
                out[t] = strip_gt(json.loads(line))
    missing = tokens - set(out)
    if missing:
        raise KeyError(f"레코드 없음 {len(missing)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["S", "E", "SE"], default="SE")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=2, help="표본 수(행 = batch × n)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--greedy_check", type=int, default=0)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, ""):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 를 명시할 것")
    sets = json.load(open(ROOT / "results/teacher_geom_accuracy_20261201/sets.json"))
    fold = json.load(open(ROOT / "data/vla_teacher/v2/fold_split.json"))
    trB = set(fold["train"]["B"]["scenes"])
    toks = (sets["S"] if "S" in a.set else []) + (sets["E"] if "E" in a.set else [])
    si, sn = map(int, a.shard.split("/"))
    toks = toks[si::sn]
    if a.limit:
        toks = toks[:a.limit]
    recs = load_records(toks)
    for t in toks:
        if recs[t]["scene_token"] not in trB:
            raise RuntimeError(f"{t}: train.B 밖 — 교사 A 가 학습한 장면")
    meta = load_meta(TEACHER)
    if not meta.get("use_prev") or meta.get("frame_order", "prev_first") != "prev_first":
        raise SystemExit("교사 meta 가 캐시 생성 설정과 다름")
    from transformers import LogitsProcessorList, Qwen2VLForConditionalGeneration
    data_dir = resolve_data_dir("data/vla_teacher/v2")
    proc = make_processor(TEACHER, meta["pixels"]); tok = proc.tokenizer; tok.padding_side = "left"
    grammar = AG.load_grammar(tok, data_dir=data_dir)
    IMEND, EOT = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    model = Qwen2VLForConditionalGeneration.from_pretrained(TEACHER, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to("cuda").eval()
    print(f"[attn] {exact_fp32_attention(torch.bfloat16)}", flush=True)
    patch_visual_per_image(model)
    n_ans = 547

    def encode(chunk):
        texts, imgs = [], []
        for t in chunk:
            r = recs[t]
            texts.append(proc.apply_chat_template(build_messages(system_text(r, meta["system"]), build_user_text(r), 12),
                                                  tokenize=False, add_generation_prompt=True))
            imgs.extend(load_images(r, True, "prev_first"))
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        return enc

    if a.greedy_check:
        cache = {}
        for f in ("teacher_A.jsonl",):
            for line in open(ROOT / "data/nuscenes/laq_cache/_index" / f):
                k = line.find('"token": "'); t = line[k + 10:k + 42]
                if t in set(toks[:a.greedy_check]):
                    cache[t] = json.loads(line)["gen_text"]
        same = 0
        for s in range(0, a.greedy_check, a.batch):
            chunk = toks[s:min(s + a.batch, a.greedy_check)]
            enc = encode(chunk); P = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, min_new_tokens=n_ans, max_new_tokens=n_ans, eos_token_id=[IMEND, EOT],
                                     pad_token_id=tok.pad_token_id, logits_processor=LogitsProcessorList([AG.make_logits_processor(grammar, P, len(chunk))]))
            for t, g in zip(chunk, out[:, P:]):
                same += tok.decode(g.tolist(), skip_special_tokens=False) == cache[t]
        res = dict(greedy_check=a.greedy_check, identical=same)
        print(json.dumps(res), flush=True)
        json.dump(res, open(a.out + ".greedy_check.json", "w"))
        return

    done = {}
    if os.path.exists(a.out):
        lines = open(a.out).read().split("\n")
        if lines and lines[-1].strip():
            try:
                json.loads(lines[-1])
            except json.JSONDecodeError:
                lines = lines[:-1]; open(a.out, "w").write("\n".join(lines) + ("\n" if lines else ""))
        for l in (x for x in lines if x.strip()):
            r = json.loads(l); done[r["token"]] = done.get(r["token"], 0) + 1
    # 일부만 있는 표본은 그 표본 줄을 지우고 다시 만든다(배치 경계에서만 쓰므로 원래 생기지 않음 — 생기면 원인 확인용으로 개수 출력)
    partial = [t for t, c in done.items() if c != a.n]
    if partial:
        raise RuntimeError(f"부분 표본 {len(partial)} — 출력 파일 손상, 수동 확인")
    todo = [t for t in toks if t not in done]
    f = open(a.out, "a"); t0 = time.time(); nd = 0
    torch.cuda.reset_peak_memory_stats()
    for bi, s in enumerate(range(0, len(todo), a.batch)):
        chunk = todo[s:s + a.batch]
        # num_return_sequences 는 쓰지 않는다: transformers 4.46 Qwen2-VL 은 pixel_values(패치 축)를 표본 축처럼 반복해 영상과 행이 어긋날 수 있다.
        #   표본을 N 번 복제해 행으로 넣는다(같은 프롬프트·영상, 시각 순전파 N 배 — 결과는 같은 분포의 독립 표집).
        enc = encode([t for t in chunk for _ in range(a.n)]); P = enc["input_ids"].shape[1]
        torch.manual_seed(a.seed + si * 100000 + toks.index(chunk[0]))
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_k=0, top_p=1.0,
                                 min_new_tokens=n_ans, max_new_tokens=n_ans, eos_token_id=[IMEND, EOT], pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList([AG.make_logits_processor(grammar, P, len(chunk) * a.n)]))
        gen = out[:, P:]
        if gen.shape[1] != n_ans:
            raise RuntimeError(f"생성 길이 {gen.shape[1]}")
        for i, g in enumerate(gen):
            t = chunk[i // a.n]
            txt = tok.decode(g.tolist(), skip_special_tokens=False)
            try:
                C2.parse_answer(txt); ok = True
            except ValueError:
                ok = False
            f.write(json.dumps(dict(token=t, k=i % a.n, gen_text=txt, parse_ok=ok)) + "\n")
        f.flush(); nd += len(chunk)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {len(done) + nd}/{len(toks)} {el / nd:.2f} s/표본(N={a.n}) 남은 {(len(todo) - nd) * el / nd / 3600:.2f} h "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    json.dump(dict(s_per_sample=(time.time() - t0) / max(nd, 1), n=a.n, temperature=a.temperature, batch=a.batch,
                   peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, samples=nd), open(a.out + ".cost.json", "w"))


if __name__ == "__main__":
    main()
