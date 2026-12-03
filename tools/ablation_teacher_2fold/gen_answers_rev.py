# 수정(2026-12-03): gen_answers.py 사본(실행 중 원본 무수정) — 역순 보조 처리: frames 를 뒤에서부터, 배치마다 정방향 출력(shard0of1)에 이미 있는 token 은 건너뛰지 않고 그 지점에서 멈춘다(겹치면 종료). 생성 경로는 원본과 같다. 원 설명: ablation 교사 2-fold 실험 1(docs/ablation_teacher_2fold_20261203.md §2).
"""교사(merged_fold{A,B}_qa) 답 생성 — tools/vla_teacher/extract_teacher_cache_v2.py run() 의 생성 부분과 같은 경로
(processor·system·user 프롬프트·영상 12 장 prev_first·영상별 시각 인코더·bf16·SDPA·탐욕·answer_grammar 제약·547 토큰·왼쪽 패딩 배치).
은닉 상태는 만들지 않는다. 추가로 정답 토큰 교사 강제 순전파 정확도(sft_common.tokenize_answer 감독 마스크)를 표본별로 잰다.

  --mode cachecheck : 캐시 배정 목록 앞 --n 표본(캐시와 같은 순서, 배치 --batch)을 다시 생성 → 캐시 gen_ids 와 대조
  --mode gen        : frames.json 의 --shard i/k 표본 전부 생성(+ 교사 강제 정확도). 재개 = 출력 jsonl 에 있는 token 건너뛰지 않고 이어서(완료분만 기록)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import laq_cache_layout as LY  # noqa: E402
import answer_grammar as AG  # noqa: E402
import extract_teacher_cache_v2 as E  # noqa: E402
import sft_common as S  # noqa: E402

OUT = ROOT / "results/ablation_teacher_2fold_20261203"
MODEL = {T: f"/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_fold{T}_qa" for T in "AB"}


def check_gpu():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd not in ("0", "2", "3"):
        raise SystemExit("CUDA_VISIBLE_DEVICES 는 0/2/3 중 하나(GPU1 금지)")
    if cvd == "0" and os.environ.get("HIPAD_ALLOW_GPU0") != "1":
        raise SystemExit("GPU0 은 HIPAD_ALLOW_GPU0=1")


class Teacher:
    def __init__(self, T):
        import torch
        from transformers import Qwen2VLForConditionalGeneration
        self.T = T
        m = json.load(open(ROOT / "data/nuscenes/laq_cache/plan/_meta.json"))["teachers"][T]
        if os.path.realpath(m["checkpoint"]) != os.path.realpath(MODEL[T]):
            raise RuntimeError(f"캐시 교사 경로 {m['checkpoint']} != {MODEL[T]}")
        g = m["generation"]
        self.meta = S.load_meta(MODEL[T])
        self.dd = S.resolve_data_dir(None)
        self.fo = self.meta.get("frame_order", "prev_first")
        assert g["attn"] == "sdpa" and g["dtype"] == "bf16" and g["frame_order"] == self.fo and g["visual"] == "per_image"
        self.proc = S.make_processor(MODEL[T], self.meta["pixels"])
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.template = LY.answer_template(self.tok)
        self.grammar = AG.load_grammar(self.tok, data_dir=self.dd)
        ids_of = self.tok.convert_tokens_to_ids
        self.IMEND, self.EOT = ids_of("<|im_end|>"), ids_of("<|endoftext|>")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL[T], torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        self.model.to("cuda").eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        E.patch_visual_per_image(self.model)
        self.sys0 = None
        self.action_ids = set(self.tok.convert_tokens_to_ids([f"<action_{k}>" for k in range(2048)]))

    def text(self, r):
        sysm = S.system_text(r, self.meta["system"])
        if self.sys0 is None:
            self.sys0 = sysm
        if sysm != self.sys0:
            raise RuntimeError("system 문장이 표본마다 다르다")
        ego = (r.get("prompt_parts") or {}).get("ego")
        if not ego or ego not in S.build_user_text(r).split("\n"):
            raise RuntimeError(f"{r['token']}: 자차 상태 줄 없음(프롬프트 B안 위반)")
        return self.proc.apply_chat_template(S.build_messages(sysm, S.build_user_text(r), 12), tokenize=False,
                                             add_generation_prompt=True)

    def generate(self, recs):
        """recs: GT 를 지운 레코드 목록 → [gen_ids(547)]. 캐시 run() 과 같은 호출."""
        import torch
        from transformers import LogitsProcessorList
        texts, imgs = [], []
        for r in recs:
            texts.append(self.text(r))
            imgs.extend(S.load_images(r, True, self.fo))
        enc = self.proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        P = enc["input_ids"].shape[1]
        gen_kw = dict(do_sample=False, min_new_tokens=LY.ANSWER_TOKENS, max_new_tokens=LY.ANSWER_TOKENS,
                      eos_token_id=[self.IMEND, self.EOT], pad_token_id=self.tok.pad_token_id, use_cache=True)
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kw, logits_processor=LogitsProcessorList(
                [AG.make_logits_processor(self.grammar, P, len(recs))]))
        gen = out[:, P:]
        if gen.shape[1] != LY.ANSWER_TOKENS:
            raise RuntimeError(f"생성 길이 {gen.shape[1]}")
        return [g.tolist() for g in gen.cpu()]

    def teacher_forced(self, rec):
        """정답 토큰 교사 강제 → 감독 위치 argmax 정확도(전체·폴더별·행동). sft_loss 와 같은 마스크(tokenize_answer)."""
        import torch
        text = self.text(E.strip_gt(rec))
        enc = self.proc(text=[text], images=S.load_images(rec, True, self.fo), return_tensors="pt")
        p_ids = enc["input_ids"][0].tolist()
        a_ids, a_lab, _ = S.tokenize_answer(self.tok, rec)
        ids = torch.tensor([p_ids + a_ids], device="cuda")
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                     pixel_values=enc["pixel_values"].to("cuda", torch.bfloat16), image_grid_thw=enc["image_grid_thw"].to("cuda"))
        with torch.no_grad():
            h = S.lm_forward(self.model, batch, "mrope").last_hidden_state[0]
            P = len(p_ids)
            hs = h[P - 1:P - 1 + len(a_ids)]
            pred = self.model.lm_head(hs).float().argmax(-1).cpu().tolist()
        pos_folder = {}
        for k in LY.ANSWER_FOLDERS:
            for q in self.template[k]:
                pos_folder[q] = k
        st = {}
        for q, (lab, pr) in enumerate(zip(a_lab, pred)):
            if lab == -100:
                continue
            for key in ("all", pos_folder.get(q, "other")) + (("action_tok",) if lab in self.action_ids else ()):
                c = st.setdefault(key, [0, 0]); c[0] += int(pr == lab); c[1] += 1
        return st


def gt_records(split, tokens):
    tokens = set(tokens)
    out = {}
    for line in open(ROOT / f"data/vla_teacher/v2/teacher_gt_{split}.jsonl"):
        r = json.loads(line)
        if r["token"] in tokens:
            out[r["token"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, choices=["A", "B"])
    ap.add_argument("--mode", required=True, choices=["cachecheck", "gen"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no_tf", action="store_true")
    a = ap.parse_args()
    check_gpu()
    import torch
    t0 = time.time()
    te = Teacher(a.teacher)
    print(f"[load] teacher {a.teacher} {time.time() - t0:.0f}s", flush=True)
    if a.mode == "cachecheck":
        items, _, _ = E.assigned_records(te.dd, E.FOLD_FILE, a.teacher, "fold")
        items = items[:a.n]
        idx = {}
        for line in open(ROOT / f"data/nuscenes/laq_cache/_index/teacher_{a.teacher}.jsonl"):
            r = json.loads(line)
            idx[r["token"]] = r["gen_ids"]
        res = []
        for s in range(0, len(items), a.batch):
            ch = items[s:s + a.batch]
            gens = te.generate([E.strip_gt(r) for _, r in ch])
            for (part, r), g in zip(ch, gens):
                c = idx[r["token"]]
                mm = [i for i, (x, y) in enumerate(zip(g, c)) if x != y]
                res.append(dict(token=r["token"], part=part, equal=not mm, n_mismatch=len(mm), first_mismatch=mm[0] if mm else -1))
        out = dict(teacher=a.teacher, batch=a.batch, n=len(res), n_equal=sum(x["equal"] for x in res),
                   peak_gb=torch.cuda.max_memory_allocated() / 2**30, rows=res)
        p = OUT / f"cachecheck_{a.teacher}_b{a.batch}_n{a.n}.json"
        json.dump(out, open(p, "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
        return
    fr = json.load(open(OUT / "frames.json"))["frames"]
    i, k = map(int, a.shard.split("/"))
    fr = fr[i::k]
    outp = OUT / "gen" / f"teacher_{a.teacher}_rev.jsonl"
    done = set()
    if outp.exists():
        for line in open(outp):
            done.add(json.loads(line)["token"])
    todo = [f for f in fr if f["token"] not in done][::-1]
    fwd = OUT / "gen" / f"teacher_{a.teacher}_shard0of1.jsonl"

    def fwd_done():
        return {json.loads(l)["token"] for l in open(fwd)} if fwd.exists() else set()
    recs = gt_records("train", [f["token"] for f in todo])
    print(f"[gen] teacher {a.teacher} shard {a.shard}: {len(fr)} 표본, 완료 {len(done)}, 할 일 {len(todo)}", flush=True)
    fo = open(outp, "a")
    t1, n = time.time(), 0
    for s in range(0, len(todo), a.batch):
        ch = todo[s:s + a.batch]
        fd = fwd_done()
        if any(f["token"] in fd for f in ch):
            print("정방향과 만남 → 종료", flush=True)
            break
        gens = te.generate([E.strip_gt(recs[f["token"]]) for f in ch])
        for f, g in zip(ch, gens):
            rec = recs[f["token"]]
            e = dict(token=f["token"], scene=f["scene"], fold=f["fold"], teacher=a.teacher,
                     role="infold" if f["infold_teacher"] == a.teacher else "oof", batch=a.batch, gen_ids=g)
            ok, bad = te.grammar.accepts(g)
            e["grammar_ok"] = bool(ok)
            e["gen_text"] = LY.token_char_offsets(te.tok, g)[0]
            if not a.no_tf:
                e["tf"] = te.teacher_forced(rec)
            fo.write(json.dumps(e) + "\n"); fo.flush()
            n += 1
        el = time.time() - t1
        print(f"  [{len(done) + n}/{len(fr)}] {el / n:.2f}s/표본 peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
              f"ETA {(len(todo) - n) * el / n / 3600:.2f}h", flush=True)
    fo.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
