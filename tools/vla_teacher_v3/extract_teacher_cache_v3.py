# 수정(2026-12-01): 교사 재생성 v3 — 교사 생성 답 캐시 추출(Q1 main / Q2 far). v2 extract_teacher_cache_v2.py 의 저장·검사
#   함수를 import 해 그대로 쓰고(무수정), 문법 표·위치·영상 적재만 v3 판으로 바꾼다. 설계 docs/teacher_regen_v3_20261201.md §4.
"""흐름(표본마다, v2 와 같음): 프롬프트(GT 필드 제거) → 문법 제약 탐욕 생성(고정 길이) → 프롬프트+생성 1 회 순전파 →
layer 18 은닉 상태를 고정 위치로 잘라 폴더별 저장 {'hidden': (L, 1536) bf16, 'attn_mask': (L,) uint8}.
  --qtype main : 폴더 context(현재 6 캠 영상 1,080 + user 텍스트) · detection · tracking · motion · map · plan · action (v2 와 같은 길이·의미)
                 + more((K−8)×57). 색인 <out>/_index/teacher_<T>.jsonl
  --qtype far  : 폴더 far(M×26). 색인 <out>/_index_far/teacher_<T>.jsonl (학생 로더의 _index 글롭과 섞이지 않게 분리)
출력 기본 data/nuscenes/laq_cache_v3 — v2 캐시(laq_cache, qwen_l18) 경로에는 쓰지 않는다(경로 검사).
GPU 실행은 사용자 승인 뒤(scripts/vla_teacher_v3/run_v3_nusc_teacher.sh). CPU 스모크: smoke_extract_v3_cpu.py(소형 무작위 모델).
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import common_v3 as C3  # noqa: E402
import grammar_v3 as G3  # noqa: E402
import layout_v3 as LY3  # noqa: E402
import sft_v3 as SV  # noqa: E402
import sft_common as S  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import extract_teacher_cache_v2 as E2  # noqa: E402  (저장·검사·배정 함수 재사용)

OUT_ROOT = "/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v3"
PROTECTED = ("qwen_l18", "laq_cache", "laq_cache_valonly_teacherA", "laq_cache_valonly_teacherB")
META_FIXED = ("L", "hidden_dim", "layer", "answer_tokens", "positions_sha256", "constrained_decoding", "answer_grammar_sha256")


def out_root_checked(p):
    p = Path(p).resolve()
    if any(part in PROTECTED for part in p.parts):
        raise SystemExit(f"[거부] 출력 {p} 이 v2 캐시 경로 — 덮어쓰기 금지")
    return p


def train_answers(data_dir, qtype):
    f = Path(data_dir) / (f"teacher_gt_train.jsonl" if qtype == "main" else "teacher_far_train.jsonl")
    out = []
    with open(f) as fh:
        for line in fh:
            out.append(json.loads(line)["answer"])
    return out, E2.file_sha256(f) if hasattr(E2, "file_sha256") else S.file_sha256(f)


def build_grammar(tok, data_dir, qtype, k_total, m_far, max_train=0):
    T = G3.grammar_table(tok, qtype, k_total, m_far)
    ans, sha = train_answers(data_dir, qtype)
    if max_train:
        ans = ans[:max_train]
    g = G3.GrammarV3(T, G3.build_base(tok, T, ans))
    g.info = dict(name=G3.CONSTRAINT_NAME[qtype], train_sha256=sha, n_train_answers=len(ans), n_pos=T["n_pos"])
    return T, g


def records(data_dir, fold_file, teacher, qtype):
    items, fdoc, _ = E2.assigned_records(data_dir, fold_file, teacher, "fold")
    if qtype == "main":
        return items, fdoc
    far = {}
    for split in ("train", "val"):
        far.update(SV.far_rows(data_dir, split))
    miss = [r["token"] for _, r in items if r["token"] not in far]
    if miss:
        raise SystemExit(f"Q2 행 없는 배정 표본 {len(miss)}")
    return [(p, far[r["token"]]) for p, r in items], fdoc


def far_variant(items, variant):
    """관문 대조(평가 전용). lowres: 같은 띠를 v2 축척 정보로. shuffle: 영상·띠를 다른 장면 표본의 것으로(자차 상태 줄·정답 표본은
    그대로) — 짝 = token sha1 순 i → i + n/2 이후 첫 다른 장면(teacher_geom_accuracy 섞은 프레임 규칙과 같은 방식)."""
    import copy
    import hashlib
    out = []
    if variant == "lowres":
        for p, r in items:
            r = copy.deepcopy(r); r["crops"]["variant"] = "lowres"; out.append((p, r))
        return out
    if variant != "shuffle":
        raise ValueError(variant)
    order = sorted(range(len(items)), key=lambda i: hashlib.sha1(items[i][1]["token"].encode()).hexdigest())
    n = len(order)
    for k, i in enumerate(order):
        p, r = items[i]
        j = None
        for d in range(n // 2, n // 2 + n):
            cand = items[order[(k + d) % n]][1]
            if cand["scene_token"] != r["scene_token"]:
                j = cand; break
        if j is None:
            raise SystemExit("섞을 다른 장면 표본이 없다")
        r = copy.deepcopy(r)
        for key in ("cams", "cams_prev", "crops", "prev_available"):
            r[key] = copy.deepcopy(j[key])
        r["prompt"] = dict(r["prompt"], user="\n".join([r["prompt_parts"]["instruction"], j["prompt_parts"]["rows"],
                                                          r["prompt_parts"]["ego"]]))
        r["shuffled_from"] = j["token"]
        out.append((p, r))
    return [out[order.index(i)] for i in range(n)]


def run(a):
    dev = S.require_gpu_env(allow_cpu=(a.device == "cpu"))
    import torch
    from transformers import Qwen2VLForConditionalGeneration, LogitsProcessorList
    root = out_root_checked(a.out_root)
    SV.install_chain()
    meta = S.load_meta(a.model)
    chain = S.verify_teacher_chain(meta, a.teacher, a.fold_file)
    data_dir = S.resolve_data_dir(a.data_dir or meta.get("data_dir"))
    k_total = int(json.load(open(Path(data_dir) / "stats_train.json"))["k_total"])
    m_far = int(json.load(open(Path(data_dir) / "stats_train.json"))["m_far"])
    items, fdoc = records(data_dir, a.fold_file, a.teacher, a.qtype)
    n_assigned = len(items)
    if a.tokens_file:                                  # 관문 평가 부분집합(예: E 2,000 — train.B, 교사 A 미학습)
        want = json.load(open(a.tokens_file))
        want = want["E"] if isinstance(want, dict) else want
        by = {r["token"]: (p, r) for p, r in items}
        miss = [t for t in want if t not in by]
        if miss:
            raise SystemExit(f"--tokens_file 표본 {len(miss)} 개가 교사 {a.teacher} 배정 밖(교차 적합 위반)")
        items = [by[t] for t in want]
    if a.far_variant != "real":
        if a.qtype != "far" or not a.text_only:
            raise SystemExit("--far_variant 는 --qtype far --text_only 관문 대조 전용")
        items = far_variant(items, a.far_variant)
    if a.max_samples:
        items = items[:a.max_samples]
    items = [(p, E2.strip_gt(r)) for p, r in items]
    proc = S.make_processor(a.model, meta["pixels"])
    tok = proc.tokenizer
    tok.padding_side = "left"
    if len(tok) != meta["vocab_after"]:
        raise SystemExit(f"토크나이저 크기 {len(tok)} != 학습 {meta['vocab_after']}")
    T, grammar = build_grammar(tok, data_dir, a.qtype, k_total, m_far, a.max_train_answers)
    pos = LY3.positions(T)
    n_ans = T["n_answer"]
    ids_of = tok.convert_tokens_to_ids
    IMG, VEND, IMEND, EOT = ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>"), ids_of("<|endoftext|>")
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=dt, attn_implementation="sdpa")
    model.to("cpu" if dev == "cpu" else "cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    E2.patch_visual_per_image(model)
    D = int(model.config.hidden_size)
    folders = (("context",) + LY3.V2_FOLDERS + ("more",)) if a.qtype == "main" else ("far",)
    r0 = items[0][1]
    sys0 = S.system_text(r0, meta["system"])
    n_user = len(tok(S.build_user_text(r0), add_special_tokens=False)["input_ids"])
    Ls = {k: len(pos[k]) for k in folders if k != "context"}
    if a.qtype == "main":
        Ls["context"] = LY.NUM_CAMS * LY.TOKENS_PER_CAM + n_user
    pos_sha = E2.sha_text(json.dumps({k: pos[k] for k in pos}, sort_keys=True) + f"|{a.qtype}|ctx{Ls.get('context')}")
    tinfo = dict(checkpoint=str(Path(a.model).resolve()), checkpoint_sha=E2.checkpoint_sha(a.model),
                 teacher_meta_sha256=S.file_sha256(Path(a.model) / "teacher_meta.json"), fold=a.teacher, n_assigned=n_assigned,
                 generate=fdoc["assignment"][f"teacher_{a.teacher}"]["generate"], fold_sha256=fdoc["sha256"], chain=chain,
                 answer_grammar=grammar.info, script_sha256=S.file_sha256(__file__), qtype=a.qtype,
                 started=datetime.datetime.now().isoformat(timespec="seconds"))
    for k in ([] if a.text_only else folders):
        E2.update_meta(root / k, dict(folder=k, L=Ls[k], hidden_dim=D, dtype="bfloat16", layer=a.layer, answer_tokens=n_ans,
                                      positions_sha256=pos_sha, answer_positions=pos.get(k), qtype=a.qtype,
                                      source="teacher-generated answer (GT 아님)", created_by="수정(2026-12-01): 교사 재생성 v3",
                                      prompt_mode="B", ego_in_prompt=True, teacher_chain_verified=True,
                                      constrained_decoding=grammar.info["name"], answer_grammar_sha256=grammar.info["train_sha256"]),
                       a.teacher, tinfo)
    idx_dir = root / (("_gate_" + a.qtype + "_" + a.far_variant) if a.text_only else ("_index" if a.qtype == "main" else "_index_far"))
    idx_dir.mkdir(parents=True, exist_ok=True)
    idx_path = idx_dir / f"teacher_{a.teacher}.jsonl"
    index = E2.read_index(idx_path)
    todo = [(p, r) for p, r in items if r["token"] not in index]
    print(f"[v3 {a.qtype}] teacher_{a.teacher} 배정 {n_assigned} 이번 {len(items)} 할 일 {len(todo)} L {Ls} -> {root}", flush=True)
    gen_kw = dict(do_sample=False, min_new_tokens=n_ans, max_new_tokens=n_ans, eos_token_id=[IMEND, EOT],
                  pad_token_id=tok.pad_token_id, use_cache=True)
    fidx = open(idx_path, "a")
    t0, done = time.time(), 0
    cur_block = range(6, 12)
    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        texts, imgs, nimg = [], [], []
        for _, r in chunk:
            if S.system_text(r, meta["system"]) != sys0:
                raise RuntimeError("system 문장이 표본마다 다르다")
            n_i = SV.n_images(r, True)
            texts.append(proc.apply_chat_template(S.build_messages(sys0, S.build_user_text(r), n_i), tokenize=False,
                                                  add_generation_prompt=True))
            ims = SV.load_images_v3(r)
            if len(ims) != n_i:
                raise RuntimeError(f"{r['token']}: 영상 {len(ims)} != {n_i}")
            imgs += ims; nimg.append(n_i)
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(dt)
        P = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw, logits_processor=LogitsProcessorList(
                [G3.make_logits_processor(grammar, P, len(chunk))]))
        gen = out[:, P:]
        if gen.shape[1] != n_ans:
            raise RuntimeError(f"생성 길이 {gen.shape[1]} != {n_ans}")
        if a.text_only:                                # 관문 평가: 생성 문장만 기록(은닉 상태 저장 없음)
            for bi, (part, r) in enumerate(chunk):
                ids = gen[bi].tolist()
                g_ok, g_bad = grammar.accepts(ids + [IMEND])
                text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                fidx.write(json.dumps(dict(token=r["token"], teacher=a.teacher, part=part, qtype=a.qtype, variant=a.far_variant,
                                           shuffled_from=r.get("shuffled_from"), gen_text=text, grammar_ok=bool(g_ok)),
                                      ensure_ascii=False) + "\n")
                done += 1
            fidx.flush()
            el = time.time() - t0
            print(f"  [{s + len(chunk)}/{len(todo)}] {el / max(done, 1):.2f}s/표본", flush=True)
            continue
        full = torch.cat([enc["input_ids"], gen], 1)
        am = torch.cat([enc["attention_mask"], torch.ones_like(gen)], 1)
        g = enc["image_grid_thw"]
        per = [int(t * h * w) for t, h, w in g.tolist()]
        img_start = [sum(nimg[:j]) for j in range(len(chunk) + 1)]
        for b0 in range(0, len(chunk), a.fwd_batch):
            b1 = min(b0 + a.fwd_batch, len(chunk))
            i0, i1 = img_start[b0], img_start[b1]
            pv = enc["pixel_values"][sum(per[:i0]):sum(per[:i1])]
            batch = dict(input_ids=full[b0:b1], attention_mask=am[b0:b1], pixel_values=pv, image_grid_thw=g[i0:i1])
            cap = {}
            hk = model.model.layers[a.layer - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
            with torch.no_grad():
                S.lm_forward(model, batch, meta.get("rope", "mrope"))
            hk.remove()
            H = cap["h"]
            for j in range(H.shape[0]):
                bi = b0 + j
                part, r = chunk[bi]
                hs = {k: H[j, [P + q for q in pos[k]]] for k in folders if k != "context"}
                if a.qtype == "main":
                    cp, (ua, ub) = LY.context_positions(full[bi, :P].tolist(), IMG, VEND, IMEND, cur_block)
                    if len(cp) != Ls["context"]:
                        raise RuntimeError(f"{r['token']}: context {len(cp)} != {Ls['context']}")
                    hs["context"] = H[j, cp]
                ids = gen[bi].tolist()
                g_ok, g_bad = grammar.accepts(ids + [IMEND])
                text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                try:
                    (C3.parse_main(text, k_total) if a.qtype == "main" else C3.parse_far(text, m_far)); p_ok, perr = True, None
                except ValueError as ex:
                    p_ok, perr = False, str(ex)[:200]
                canon = tok(text, add_special_tokens=False)["input_ids"] == ids
                e = dict(token=r["token"], teacher=a.teacher, part=part, scene_token=r["scene_token"], qtype=a.qtype,
                         gen_text=text, gen_ids=ids, grammar_ok=bool(g_ok), grammar_bad_pos=int(g_bad), parse_ok=p_ok,
                         parse_error=perr, canonical=canon, layout_ok=bool(g_ok and p_ok and canon),
                         parse_failure=not (g_ok and p_ok and canon), constrained_decoding=grammar.info["name"])
                for k in folders:
                    if tuple(hs[k].shape) != (Ls[k], D):
                        raise RuntimeError(f"{r['token']} {k}: {tuple(hs[k].shape)}")
                    E2.atomic_torch_save({"hidden": hs[k].to("cpu", torch.bfloat16).contiguous(),
                                          "attn_mask": torch.ones(Ls[k], dtype=torch.uint8)}, root / k / f"{r['token']}.pt")
                fidx.write(json.dumps(e, ensure_ascii=False) + "\n"); fidx.flush(); os.fsync(fidx.fileno())
                done += 1
                if not e["layout_ok"]:
                    raise RuntimeError(f"{r['token']}: layout_bad {e['grammar_bad_pos']} {perr} — 문법 제약 생성인데 어긋남(원인 확인 전 진행 금지)")
        el = time.time() - t0
        print(f"  [{s + len(chunk)}/{len(todo)}] {el / max(done, 1):.2f}s/표본 ETA {(len(todo) - done) * el / max(done, 1) / 3600:.2f}h", flush=True)
    fidx.close()
    print(f"DONE v3 {a.qtype} teacher_{a.teacher} {done} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["A", "B"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--qtype", choices=["main", "far"], required=True)
    ap.add_argument("--out_root", default=OUT_ROOT)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--fold_file", default=S.FOLD_FILE)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fwd_batch", type=int, default=4)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--max_samples", type=int, default=0, help="스모크 전용")
    ap.add_argument("--max_train_answers", type=int, default=0, help="스모크 전용(문법 기본 집합을 TRAIN 앞 N 개로)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tokens_file", default=None, help="관문 평가 표본 목록(json list 또는 {'E': [...]})")
    ap.add_argument("--text_only", action="store_true", help="관문 평가: 생성 문장만 색인(_gate_<qtype>_<variant>/)에 기록")
    ap.add_argument("--far_variant", choices=["real", "lowres", "shuffle"], default="real")
    a = ap.parse_args()
    os.environ.setdefault("OPENBLAS_CORETYPE", "SkylakeX")
    run(a)


if __name__ == "__main__":
    main()
