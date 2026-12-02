# 수정(2026-11-19): 새 파일 — NAVSIM(navtest·navhard)·nuScenes 교사 캐시의 "샤드 끝 짧은 배치" 표본을 배치 16 으로 다시 만든다.
#   원본 캐시는 읽기만 하고, overlay 폴더(results/teacher_cache_tailfix_20261119/<dataset>/)에 원본과 같은 형식으로 쓴다
#   (<folder>/<token>.pt = {'hidden': (L,D) bf16, 'attn_mask': (L,) uint8}, 색인 줄도 원본과 같은 키·순서).
#   계산은 원래 생성기 루프 본문을 그대로 옮겼다(extract_teacher_cache_navsim.run / extract_teacher_cache_v2.run 의
#   "for s in range(0, len(todo), a.batch)" 본문: processor 일괄 인코딩(왼쪽 패딩) → 문법 제약 탐욕 생성(배치 = 행 수) →
#   fwd_batch 4 순전파 → 18 층 hook → 고정 위치 자르기 → bf16). 바꾼 것은 "행 목록"뿐이다:
#     orig    = 원래 짧은 배치(실제 행만, 원래 크기)            → 기존 캐시와 비트 동일해야 함(재현 확인)
#     ref16   = 그 직전의 정렬된 배치 16(실제 표본 16, 원래 그대로) → 기존 캐시와 비트 동일해야 함(이 장비에서 배치 16 규약 재현 확인)
#     replica = 짧은 배치 실제 행 + 행 0 복제로 16 행             → 새 값(채움 행 출력 == 행 0 출력 확인)
#     mixed   = 짧은 배치 실제 행 + 같은 샤드의 직전 실제 표본으로 16 행 → 실제 행 출력이 replica 와 같은지, 채움 실제 표본 출력이 캐시와 같은지
#   원래 생성기에는 채움(padding)이 없다 — 마지막 묶음은 그냥 짧은 배치였다. 배치 16 을 만들기 위한 행 0 복제는 B2D 교사 서버
#   (laq_teacher_server_b2d_20261118, pad_mode="replica")와 같은 방식.
import argparse
import datetime
import hashlib
import io
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "vla_teacher"))
sys.path.insert(0, str(REPO / "tools" / "navsim"))

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["navsim_navtest", "navsim_navhard", "nuscenes"])
ap.add_argument("--teacher", required=True, choices=["A", "B"])
ap.add_argument("--out_root", default=str(REPO / "results" / "teacher_cache_tailfix_20261119"))
ap.add_argument("--mem_gib", type=float, default=40.0, help="이 프로세스 CUDA 할당 상한(GiB)")
ap.add_argument("--checks_only", action="store_true", help="overlay 를 쓰지 않고 검사만")
a = ap.parse_args()

import torch  # noqa: E402
torch.set_num_threads(4)

DATA = Path("/home1/irteam/data-vol1/src/HiP-AD/data")
ROOTS = {"navsim_navtest": DATA / "navsim" / "laq_cache", "navsim_navhard": DATA / "navsim" / "laq_cache_navhard",
         "nuscenes": DATA / "nuscenes" / "laq_cache"}
MODELS = {("navsim", "A"): REPO / "results/vla_teacher/navsim_merged_foldA_qa", ("navsim", "B"): REPO / "results/vla_teacher/navsim_merged_foldB_qa",
          ("nuscenes", "A"): REPO / "results/vla_teacher/merged_foldA_qa", ("nuscenes", "B"): REPO / "results/vla_teacher/merged_foldB_qa"}
GEN_BATCH, FWD_BATCH, LAYER = 16, 4, 18
root = ROOTS[a.dataset].resolve()
fam = "nuscenes" if a.dataset == "nuscenes" else "navsim"
model_dir = MODELS[(fam, a.teacher)]
out_dir = (Path(a.out_root) / a.dataset).resolve()
if str(out_dir).startswith(str(root) + os.sep):
    raise SystemExit("[거부] overlay 출력이 원본 캐시 안")
man_path = out_dir / f"manifest_teacher_{a.teacher}.json"
if man_path.exists() and not a.checks_only:
    raise SystemExit(f"[거부] 이미 결과가 있다: {man_path}")

import sft_common as S  # noqa: E402
import extract_teacher_cache_v2 as X  # noqa: E402

dev = S.require_gpu_env()
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 1024 ** 3 / total))   # 공용 GPU0 상한(수치에는 영향 없음)

meta = S.load_meta(str(model_dir))
cache_meta = json.load(open(root / "context" / "_meta.json"))["teachers"][a.teacher]
if X.checkpoint_sha(str(model_dir)) != cache_meta["checkpoint_sha"]:
    raise SystemExit("[거부] 교사 체크포인트 sha 가 캐시 _meta 와 다르다")

# ---------------------------------------------------------------- 표본 목록(원래 생성기와 같은 순서) + 색인
if fam == "navsim":
    import extract_teacher_cache_navsim as E  # noqa: E402
    import extract_teacher_cache_navhard as H  # noqa: E402
    LN, AGN = E.LN, E.AGN
    AGN.configure()
    if a.dataset == "navsim_navhard":
        scan = H.make_scan(H.INPUTS, root, require_copy=False)   # 복사 색인에 있는 token 은 생성 목록에서 뺀다(원래 생성 때와 같음)
    else:
        scan = E.scan_assignment
    _, items_all, _, _, _ = scan(E.NS.NAVSIM_GT_DIR, E.NS.NAVSIM_FOLD_FILE, need_records_for=a.teacher)
    shards = {f"teacher_{a.teacher}.s{k}of2.jsonl": (k, items_all[k::2]) for k in range(2)}
    N_IMG = 2 * LN.NUM_CAMS
else:
    LY, AG = X.LY, X.AG
    data_dir = REPO / "data" / "vla_teacher" / "v2"       # meta data_dir(/workspace/src/HiP-AD_refactor/data/vla_teacher/v2)의 이 장비 경로
    items_all, _, _ = X.assigned_records(data_dir, X.FOLD_FILE, a.teacher, "fold")
    items_all = [(p, X.strip_gt(r)) for p, r in items_all]
    shards = {f"teacher_{a.teacher}.jsonl": (0, items_all)}
    frame_order = meta.get("frame_order", "prev_first")
    cur_block = range(6, 12) if frame_order == "prev_first" else range(0, 6)
    N_IMG = 12

groups = []
for name, (k, items) in shards.items():
    lines = [json.loads(x) for x in open(root / "_index" / name) if x.strip()]
    if [e["token"] for e in lines] != [r["token"] for _, r in items]:
        raise SystemExit(f"[거부] {name}: 색인 순서 ≠ 생성기 배정 순서(샤드 {k}) — 배치 구성을 재현할 수 없다")
    tail = len(lines) % GEN_BATCH
    if tail:
        n = len(lines)
        groups.append(dict(index=name, n=n, tail=tail, shard=k, items=items, lines=lines,
                           tail_idx=list(range(n - tail, n)), ref_idx=list(range(n - tail - GEN_BATCH, n - tail))))
print(f"[tailfix] {a.dataset} teacher_{a.teacher}: 짧은 배치 {[(g['index'], g['n'], g['tail']) for g in groups]}", flush=True)
if not groups:
    raise SystemExit("짧은 배치 없음")

# ---------------------------------------------------------------- 모델·프로세서·문법(원래 생성기와 같은 설정)
from transformers import LogitsProcessorList, Qwen2VLForConditionalGeneration  # noqa: E402
proc = S.make_processor(str(model_dir), meta["pixels"])
tok = proc.tokenizer
tok.padding_side = "left"
if len(tok) != meta["vocab_after"]:
    raise SystemExit("토크나이저 크기 불일치")
if fam == "navsim":
    template = LN.answer_template(tok)
    grammar = AGN.load(tok, AGN.MASK_FILE, E.NS.NAVSIM_GT_DIR)
    M = AGN.load_impl()
    mk_lp = M.make_logits_processor
    ANS = LN.ANSWER_TOKENS
    FOLDERS = list(LN.FOLDERS)
    analyse = E.analyse_answer
else:
    template = LY.answer_template(tok)
    grammar = AG.load_grammar(tok, data_dir=data_dir)
    mk_lp = AG.make_logits_processor
    ANS = LY.ANSWER_TOKENS
    FOLDERS = list(LY.FOLDERS)
    analyse = X.analyse_answer
grammar_note = None
_gm = json.load(open(root / "context" / "_meta.json"))
if grammar.info["sha256"] != _gm["answer_grammar_sha256"]:
    # 수정(2026-11-19): nuScenes 문법 파일(answer_position_mask.json)은 10-26 이전 때 다시 쓰여 파일 sha 가 캐시 _meta 와 다르다.
    #   생성에 쓰이는 내용(문법 표 sha·TRAIN 파일 sha — load_grammar 가 표를 다시 계산해 대조)이 _meta 기록과 같을 때만 진행하고,
    #   나머지(위치별 허용 토큰)가 같은지는 orig/ref16 비트 동일 재현 검사가 직접 확인한다. 다르면 거부.
    ga = cache_meta.get("answer_grammar") or {}
    if not (fam == "nuscenes" and ga.get("grammar_table_sha256") == grammar.info.get("grammar_table_sha256")
            and ga.get("train_sha256") == grammar.info.get("train_sha256")):
        raise SystemExit("[거부] 문법 sha 가 캐시 _meta 와 다르다")
    grammar_note = dict(file_sha256_now=grammar.info["sha256"], file_sha256_cache_meta=_gm["answer_grammar_sha256"],
                        grammar_table_sha256_equal=True, train_sha256_equal=True,
                        note="문법 파일 바이트는 다르나 문법 표·TRAIN sha 동일 — 위치별 허용 집합 동일 여부는 orig/ref16 비트 재현으로 확인")
    print(f"[grammar] 파일 sha 다름, 표·TRAIN sha 같음: {grammar_note}", flush=True)
ids_of = tok.convert_tokens_to_ids
IMG, VEND, IMEND, EOT = ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>"), ids_of("<|endoftext|>")
dt = torch.bfloat16
model = Qwen2VLForConditionalGeneration.from_pretrained(str(model_dir), torch_dtype=dt, attn_implementation="sdpa")
model.to("cuda").eval()
print(f"[attn] {S.exact_fp32_attention(dt)}", flush=True)
for p in model.parameters():
    p.requires_grad_(False)
X.patch_visual_per_image(model)
D = int(model.config.hidden_size)
rope = "mrope"


def shard_consts(items):
    """원래 run() 이 샤드 첫 표본으로 정하는 sys0·L_ctx."""
    r0 = items[0][1]
    sys0 = S.system_text(r0, meta["system"])
    n_user = len(tok(S.build_user_text(r0), add_special_tokens=False)["input_ids"])
    if fam == "navsim":
        L_ctx = LN.NUM_CAMS * LN.TOKENS_PER_CAM + n_user
    else:
        L_ctx = LY.NUM_CAMS * LY.TOKENS_PER_CAM + n_user
    return sys0, L_ctx


def gen_chunk(chunk, sys0, L_ctx):
    """원래 생성기 배치 루프 본문(저장·색인 쓰기 제외). 반환 [(gen_ids, {folder: bf16 cpu}, agree, would_end, free_agree)], 정보."""
    texts, imgs = [], []
    for _, r in chunk:
        sysm = S.system_text(r, meta["system"])
        if sysm != sys0:
            raise RuntimeError(f"{r['token']}: system 문장이 표본마다 다르다")
        texts.append(proc.apply_chat_template(S.build_messages(sysm, S.build_user_text(r), N_IMG), tokenize=False,
                                              add_generation_prompt=True))
        if fam == "navsim":
            imgs.extend(S.load_images(r, True, "prev_first", LN.NUM_CAMS))
        else:
            imgs.extend(S.load_images(r, True, frame_order))
    enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    enc["pixel_values"] = enc["pixel_values"].to(dt)
    P = enc["input_ids"].shape[1]
    n_pad = int((enc["attention_mask"] == 0).sum())
    gen_kw = dict(do_sample=False, min_new_tokens=ANS, max_new_tokens=ANS,
                  eos_token_id=[IMEND, EOT], pad_token_id=tok.pad_token_id, use_cache=True)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kw, logits_processor=LogitsProcessorList([mk_lp(grammar, P, len(chunk))]))
    gen = out[:, P:]
    if gen.shape[1] != ANS:
        raise RuntimeError(f"생성 길이 {gen.shape[1]} != {ANS}")
    full = torch.cat([enc["input_ids"], gen], 1)
    am = torch.cat([enc["attention_mask"], torch.ones_like(gen)], 1)
    results = []
    g = enc["image_grid_thw"]
    per = [int(t * h * w) for t, h, w in g.tolist()]
    for b0 in range(0, len(chunk), FWD_BATCH):
        sl = slice(b0, b0 + FWD_BATCH)
        i0, i1 = N_IMG * b0, N_IMG * min(b0 + FWD_BATCH, len(chunk))
        pv = enc["pixel_values"][sum(per[:i0]):sum(per[:i1])]
        batch = dict(input_ids=full[sl], attention_mask=am[sl], pixel_values=pv, image_grid_thw=g[i0:i1])
        cap = {}
        hk = model.model.layers[LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
        with torch.no_grad():
            o = S.lm_forward(model, batch, rope)
        hk.remove()
        Hh = cap["h"]
        last = o.last_hidden_state
        for j in range(Hh.shape[0]):
            bi = b0 + j
            if fam == "navsim":
                ctx_pos, (ua, ub) = LN.context_positions(full[bi, :P].tolist(), IMG, VEND, IMEND)
            else:
                ctx_pos, (ua, ub) = LY.context_positions(full[bi, :P].tolist(), IMG, VEND, IMEND, cur_block)
            if len(ctx_pos) != L_ctx:
                raise RuntimeError(f"{chunk[bi][1]['token']}: context {len(ctx_pos)} != {L_ctx}")
            if tok.decode(full[bi, ua:ub].tolist()) != S.build_user_text(chunk[bi][1]):
                raise RuntimeError(f"{chunk[bi][1]['token']}: context 텍스트 구간 불일치")
            with torch.no_grad():
                lg = model.lm_head(last[j, P - 1:P - 1 + ANS + 1])
                am_ = lg.argmax(-1)
                gi, gv = grammar.gather_index(grammar.replay_keys(gen[bi].tolist()), lg.device)
                amc = gi.gather(1, lg[:ANS].gather(1, gi).masked_fill(~gv, float("-inf")).argmax(-1, keepdim=True))[:, 0]
            agree = float((amc == gen[bi]).float().mean())
            free_agree = float((am_[:ANS] == gen[bi]).float().mean())
            would_end = int(am_[-1]) in (IMEND, EOT)
            hs = {"context": Hh[j, ctx_pos]}
            for k in FOLDERS[1:]:
                hs[k] = Hh[j, [P + q for q in template[k]]]
            results.append((gen[bi].tolist(), {k: v.to("cpu", torch.bfloat16).contiguous() for k, v in hs.items()}, agree, would_end,
                            free_agree))
    return results, dict(rows=len(chunk), P=int(P), left_pad_tokens=n_pad, gen=GEN_BATCH if len(chunk) == GEN_BATCH else len(chunk),
                         fwd=FWD_BATCH, max_reserved_gib=round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2))


def index_entry(part, r, res, shard):
    """원래 생성기의 색인 줄과 같은 키·순서."""
    gen_ids, _, agree, would_end, free_agree = res
    if fam == "navsim":
        e = dict(token=r["token"], teacher=a.teacher, part=part, scene_token=r["log_name"], log_name=r["log_name"],
                 is_scene_frame=bool(r.get("is_scene_frame")), shard=shard)
    else:
        e = dict(token=r["token"], teacher=a.teacher, part=part, scene_token=r["scene_token"])
    e.update(analyse(tok, gen_ids, template, grammar))
    e.update(fwd_gen_agree=round(agree, 5), unconstrained_agree=round(free_agree, 5), would_end_after=would_end, gen_ids=gen_ids)
    return e


def load_cache(t):
    return {k: torch.load(root / k / f"{t}.pt", map_location="cpu", weights_only=True)["hidden"] for k in FOLDERS}


def eq_res(x, y):
    return x[0] == y[0] and all(torch.equal(x[1][k], y[1][k]) for k in FOLDERS)


def eq_cache(res, c, line):
    return res[0] == line["gen_ids"] and all(torch.equal(res[1][k], c[k]) for k in FOLDERS)


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


report = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), dataset=a.dataset, teacher=a.teacher,
              cache_root=str(root), model=str(model_dir), checkpoint_sha=cache_meta["checkpoint_sha"],
              cache_script_sha256=cache_meta.get("script_sha256"),
              generator=("tools/vla_teacher/extract_teacher_cache_navsim.py" + (" via tools/navsim/extract_teacher_cache_navhard.py" if a.dataset == "navsim_navhard" else ""))
              if fam == "navsim" else "tools/vla_teacher/extract_teacher_cache_v2.py",
              current_generator_sha256=S.file_sha256(Path(E.__file__) if fam == "navsim" else Path(X.__file__)),
              torch=torch.__version__, transformers=__import__("transformers").__version__, gpu=torch.cuda.get_device_name(0),
              grammar_note=grammar_note, groups=[], samples=[])
ok = True
new_vals = {}
for g in groups:
    items, lines = g["items"], g["lines"]
    sys0, L_ctx = shard_consts(items)
    shard = lines[0]["shard"] if fam == "navsim" else None
    tail_rows = [items[i] for i in g["tail_idx"]]
    ref_rows = [items[i] for i in g["ref_idx"]]
    gr = dict(index=g["index"], n_lines=g["n"], tail=g["tail"], tail_tokens=[r["token"] for _, r in tail_rows],
              ref16_tokens=[r["token"] for _, r in ref_rows])
    # orig: 원래 짧은 배치 → 캐시·색인 줄 재현
    res_o, gr["binfo_orig"] = gen_chunk(tail_rows, sys0, L_ctx)
    gr["orig"] = []
    for (part, r), res, i in zip(tail_rows, res_o, g["tail_idx"]):
        c = load_cache(r["token"])
        bit = eq_cache(res, c, lines[i])
        ent = index_entry(part, r, res, shard)
        idx_eq = ent == lines[i] and list(ent) == list(lines[i])
        gr["orig"].append(dict(token=r["token"], bit_equal=bit, index_line_equal=idx_eq,   # 수정(2026-11-19): 재현 실패 시 크기
                               tok_same=sum(int(x == y) for x, y in zip(res[0], lines[i]["gen_ids"])),
                               diff={k: (float((res[1][k].float() - c[k].float()).abs().max()),
                                         float((res[1][k].float() - c[k].float()).abs().mean())) for k in FOLDERS}))
        ok &= bit and idx_eq
    # ref16: 직전 정렬 배치 16(실제 표본) → 캐시 재현(이 장비·버전에서 배치 16 규약이 원본과 같은지)
    res_r, gr["binfo_ref16"] = gen_chunk(ref_rows, sys0, L_ctx)
    gr["ref16"] = []
    for (part, r), res, i in zip(ref_rows, res_r, g["ref_idx"]):
        c = load_cache(r["token"])
        bit = eq_cache(res, c, lines[i])
        idx_eq = index_entry(part, r, res, shard) == lines[i]
        # 수정(2026-11-19): 재현 실패 시 크기를 남긴다(생성 토큰 일치 수, 폴더별 최대·평균 절대차)
        gr["ref16"].append(dict(token=r["token"], bit_equal=bit, index_line_equal=idx_eq,
                                tok_same=sum(int(x == y) for x, y in zip(res[0], lines[i]["gen_ids"])),
                                diff={k: (float((res[1][k].float() - c[k].float()).abs().max()),
                                          float((res[1][k].float() - c[k].float()).abs().mean())) for k in FOLDERS}))
    gr["ref16_all_bit_equal"] = all(x["bit_equal"] and x["index_line_equal"] for x in gr["ref16"])
    ok &= gr["ref16_all_bit_equal"]
    # replica: 실제 행 + 행 0 복제 → 새 값
    rows_rep = tail_rows + [tail_rows[0]] * (GEN_BATCH - len(tail_rows))
    res_p, gr["binfo_replica"] = gen_chunk(rows_rep, sys0, L_ctx)
    gr["replica_pad_rows_equal_row0"] = all(eq_res(res_p[j], res_p[0]) for j in range(len(tail_rows), GEN_BATCH))
    ok &= gr["replica_pad_rows_equal_row0"]
    # mixed: 실제 행 + 같은 샤드 직전 실제 표본(ref16 뒤쪽) → 실제 행 == replica, 채움 실제 표본 == 캐시
    fill_idx = g["ref_idx"][len(g["ref_idx"]) - (GEN_BATCH - len(tail_rows)):]
    rows_mix = tail_rows + [items[i] for i in fill_idx]
    res_m, gr["binfo_mixed"] = gen_chunk(rows_mix, sys0, L_ctx)
    gr["mixed_tail_equal_replica"] = [eq_res(res_m[j], res_p[j]) for j in range(len(tail_rows))]
    gr["mixed_fill_equal_cache"] = [eq_cache(res_m[len(tail_rows) + j], load_cache(items[i][1]["token"]), lines[i])
                                    for j, i in enumerate(fill_idx)]
    print(json.dumps({k: v for k, v in gr.items() if k not in ("ref16_tokens", "ref16")}, ensure_ascii=False), flush=True)
    for (part, r), res, i, ro in zip(tail_rows, res_p, g["tail_idx"], res_o):
        new_vals[r["token"]] = (part, r, res, i, g, shard, ro)
    report["groups"].append(gr)

# ---------------------------------------------------------------- overlay 쓰기
fmt_ok = True
idx_out = {}
for t, (part, r, res, i, g, shard, ro) in new_vals.items():
    old_line = g["lines"][i]
    ent = index_entry(part, r, res, shard)
    if list(ent) != list(old_line) or not ent["layout_ok"] or ent["constrained_decoding"] != old_line["constrained_decoding"]:
        raise RuntimeError(f"{t}: 색인 줄 형식/layout 이상")
    s = dict(token=t, teacher=a.teacher, part=part, index=g["index"], line_no=i, orig_batch=g["tail"],
             is_scene_frame=old_line.get("is_scene_frame"), log_name=old_line.get("log_name"), scene_token=old_line.get("scene_token"),
             tok_same=sum(int(x == y) for x, y in zip(ent["gen_ids"], old_line["gen_ids"])), n_tokens=len(old_line["gen_ids"]),
             index_fields_changed=sorted(k for k in ent if k != "gen_ids" and ent[k] != old_line[k]), files={})
    for k in FOLDERS:
        src = root / k / f"{t}.pt"
        d0 = torch.load(src, map_location="cpu", weights_only=True)
        b = io.BytesIO(); torch.save(d0, b)
        if b.getvalue() != open(src, "rb").read():
            fmt_ok = False
        h = res[1][k]
        if tuple(h.shape) != tuple(d0["hidden"].shape) or h.dtype != d0["hidden"].dtype:
            raise RuntimeError(f"{t} {k}: 모양 다름")
        obj = {"hidden": h, "attn_mask": torch.ones(h.shape[0], dtype=torch.uint8)}
        if not torch.equal(obj["attn_mask"], d0["attn_mask"]):
            raise RuntimeError(f"{t} {k}: attn_mask 다름")
        diff = (h.float() - d0["hidden"].float()).abs()
        rec = dict(sha256_old=sha_file(src), max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()))
        if not a.checks_only:
            dst = out_dir / k / f"{t}.pt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            X.atomic_torch_save(obj, dst)
            rl = torch.load(dst, map_location="cpu", weights_only=True)
            assert torch.equal(rl["hidden"], h) and torch.equal(rl["attn_mask"], obj["attn_mask"])
            assert X.check_file(dst, h.shape[0], h.shape[1], deep=True) is None
            rec["sha256_new"] = sha_file(dst)
        s["files"][k] = rec
    s["max_abs_diff"] = max(v["max_abs_diff"] for v in s["files"].values())
    report["samples"].append(s)
    idx_out.setdefault(g["index"], []).append(ent)
    print(json.dumps(dict(token=t, orig_batch=g["tail"], tok_same=f"{s['tok_same']}/{s['n_tokens']}", max_abs_diff=round(s["max_abs_diff"], 4),
                          per_folder={k: round(v["max_abs_diff"], 4) for k, v in s["files"].items()})), flush=True)
report["format_resave_bytes_equal"] = fmt_ok
report["all_checks_pass"] = bool(ok and fmt_ok)
report["checks_definition"] = dict(
    orig="원래 짧은 배치(실제 행만)로 다시 돌린 결과 == 기존 캐시(생성 토큰 + 7 폴더 torch.equal) 이고 색인 줄 전체(키 순서 포함) 동일",
    ref16="같은 샤드 직전 정렬 배치 16(실제 표본)을 다시 돌린 결과 == 기존 캐시·색인 줄(이 장비·버전이 원래 배치 16 계산을 비트 단위로 재현하는지)",
    replica="실제 행 + 행 0 복제 16 행: 채움 행 출력 == 행 0 출력. 이것이 새 값",
    mixed="실제 행 + 같은 샤드 직전 실제 표본으로 16 행: 실제 행 출력 == replica 출력(mixed_tail_equal_replica), 채움 실제 표본 == 캐시(mixed_fill_equal_cache) — 정보용, 통과 조건 아님")
if not a.checks_only:
    os.makedirs(out_dir / "_index", exist_ok=True)
    for name, ents in idx_out.items():
        with open(out_dir / "_index" / name.replace(".jsonl", ".tailfix.jsonl"), "w") as f:
            for e in ents:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    json.dump(report, open(man_path, "w"), indent=1, ensure_ascii=False)
else:
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out_dir / f"checks_only_teacher_{a.teacher}.json", "w"), indent=1, ensure_ascii=False)
print(("PASS" if report["all_checks_pass"] else "FAIL") + f": {a.dataset} teacher_{a.teacher} -> {out_dir}", flush=True)
