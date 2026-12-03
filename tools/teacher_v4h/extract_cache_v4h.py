# 수정(2026-12-03): 교사 v4H 캐시 추출 — 새 파일. v2 추출기(extract_teacher_cache_v2.py)의 함수를 import 해 쓰고(원본 무수정),
#   사용자 결정(12-03 21시대 "2번3번만 진행하자")으로 v4H 판정 전에 fold 교사가 끝나는 대로 캐시를 만든다(불통과면 폐기).
"""출력 = 새 폴더(기본 data/nuscenes/laq_cache_v4h). 기존 data/nuscenes/laq_cache 는 경로 검사로 쓰기 거부.
표본마다(2-fold 배정 그대로: 교사 A → train.B + val.B, B → train.A + val.A):
  1) 프롬프트 = v4H SFT 와 같은 입력(system data, v4 지시문·명령·자차 상태, 6 캠 × [t−1.0 s, t] = 12 장, bicubic 896×448).
     정답 관련 필드는 먼저 지운다(strip_gt + v4 키).
  2) 탐욕 생성 547 토큰, v2 문법 제약(answer_grammar_v1) — v4 정답의 앞 4 줄은 v2 정답과 문자 단위로 같으므로 7 폴더 위치
     (laq_cache_layout 템플릿)가 v2 와 같다. 인과 어텐션이라 이 547 토큰의 은닉 상태는 뒤 3 줄(More/Range/Track)과 무관 → 뒤 3 줄은
     생성하지 않는다(캐시 내용 동일, 디코드 비용 ≈ 0.42 배). bf16 병합본, 마지막 위치 로짓만(gen_v4 와 같은 prefill 메모리 수정).
  3) 은닉 상태 = fp32 병합본의 앞 18 층(layers[17] 출력, norm 전) 순전파(프롬프트 + 생성 답, SDPA math) — 머리 학습 경로와 같은 특징
     (스모크 상대오차 3.8e-6). 7 폴더 = v2 와 같은 위치 규칙(context = 현재 프레임 6 캠 영상 토큰 6 × 512 + user 텍스트), bf16 저장.
  4) reghead 폴더 = 같은 18 층 현재 프레임 영상 토큰 → RegHead3D → {'hidden': (300, 256) bf16 마지막 층 쿼리 특징,
     'attn_mask': (300,) uint8, 'decoded': (300, 23) float32(열 = DECODED_COLS)}.
  5) 색인 _index/teacher_<T>.jsonl (v2 와 같은 키 + reghead 통계). 순전파-생성 일치율은 18 층까지만 돌려 계산하지 않는다(None).
사용: python tools/teacher_v4h/extract_cache_v4h.py --teacher B --model_bf16 <merged_B> --model_fp32 <merged_B_fp32> \
        --head <sft_B/final/reghead.pt> [--out_root data/nuscenes/laq_cache_v4h] [--batch 8] [--max_samples 20]"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import extract_teacher_cache_v2 as X  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import answer_grammar as AG  # noqa: E402
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import sft_v4h as SH  # noqa: E402
import head_v4h as H  # noqa: E402

TAG = "수정(2026-12-03): 교사 v4H 캐시(7 폴더 + reghead)"
OUT_DEFAULT = "/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes/laq_cache_v4h"
V4_DIR = os.path.join(ROOT, "data/vla_teacher/v4")
V2_DIR = os.path.join(ROOT, "data/vla_teacher/v2")
TOK_PER_CAM = 512
DECODED_COLS = ["score", "cls", "x", "y", "z", "l", "w", "h", "yaw", "r_c", "r_near", "r_c_scale", "vx", "vy", "speed",
                "v_rad", "v_scale", "d1x", "d1y", "d2x", "d2y", "d3x", "d3y"]
STRIP = X.GT_KEYS + ("answer_v2", "targets_v4")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def decoded_array(d):
    import numpy as np
    cols = [d["score"], d["cls"], d["x"], d["y"], d["z"], d["size"][:, 0], d["size"][:, 1], d["size"][:, 2], d["yaw"],
            d["r_c"], d["r_near"], d["r_c_b"], d["vx"], d["vy"], d["speed"], d["v_rad"], d["v_b"]]
    cols += [d["disp"][:, t, k] for t in range(3) for k in range(2)]
    return np.stack([np.asarray(c, np.float32) for c in cols], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["A", "B"], required=True)
    ap.add_argument("--model_bf16", required=True)
    ap.add_argument("--model_fp32", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out_root", default=OUT_DEFAULT)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_samples", type=int, default=0, help="스모크 전용")
    ap.add_argument("--max_vram_gb", type=float, default=36.0)
    ap.add_argument("--shard", default=None, help="k/N: 배정 목록을 N 개 연속 구간으로 나눈 k 번째만(서로소). 색인 = _index/teacher_<T>.shard<k>of<N>.jsonl,"
                                                 " 합치기·완전성 검사 = finalize_cache_v4h.py")  # 수정(2026-12-03): v4H 캐시 GPU 분할
    a = ap.parse_args()
    root = Path(a.out_root).resolve()
    if root.name == "laq_cache" or root == Path(X.OUT_ROOT).resolve() or "laq_cache_v4h" not in root.name:
        raise SystemExit(f"[거부] 출력 {root} — 새 폴더(이름에 laq_cache_v4h)만 허용, 기존 laq_cache 덮어쓰기 금지")
    dev = S.require_gpu_env()
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, LogitsProcessorList, Qwen2VLForConditionalGeneration
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / tot), 0)
    LY.TOKENS_PER_CAM = TOK_PER_CAM          # context_positions 의 블록 길이 검사(v4 = 512/장)

    meta = S.load_meta(a.model_bf16)
    meta32 = S.load_meta(a.model_fp32)
    fdoc, _ = S.load_fold_split(S.FOLD_FILE)
    for m_ in (meta, meta32):   # 체인 검사: fold·분할 해시·v4 화소
        f_ = m_.get("fold") or {}
        if f_.get("fold") != a.teacher or f_.get("fold_sha256") != fdoc["sha256"] or m_.get("pixels") != SV.PIXELS:
            raise SystemExit(f"[거부] 병합 교사 meta 가 교사 {a.teacher}·분할 {fdoc['sha256'][:12]}·화소 {SV.PIXELS} 와 다르다: {f_} {m_.get('pixels')}")
    if meta.get("adapter_step") != meta32.get("adapter_step") or meta.get("merged_from") != meta32.get("merged_from"):
        raise SystemExit("[거부] bf16·fp32 병합본이 같은 어댑터에서 나오지 않았다")
    items, fdoc, _ = X.assigned_records(Path(V4_DIR), S.FOLD_FILE, a.teacher)
    n_assigned = len(items)
    sk = sn = None
    if a.shard:   # 수정(2026-12-03): v4H 캐시 GPU 분할 — 연속 구간(배정 순서 고정 → 구간도 고정)
        sk, sn = (int(x) for x in a.shard.split("/"))
        if not (0 <= sk < sn):
            raise SystemExit(f"--shard {a.shard}")
        per = -(-len(items) // sn)
        items = items[sk * per:(sk + 1) * per]
    if a.max_samples:
        items = items[:a.max_samples]
    items = [(p, {k: v for k, v in r.items() if k not in STRIP}) for p, r in items]

    proc = AutoProcessor.from_pretrained(a.model_bf16, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    tok = proc.tokenizer
    tok.padding_side = "left"
    if len(tok) != meta["vocab_after"]:
        raise SystemExit(f"토크나이저 {len(tok)} != 학습 {meta['vocab_after']}")
    template = LY.answer_template(tok)
    grammar = AG.load_grammar(tok, data_dir=Path(V2_DIR))
    ids_of = tok.convert_tokens_to_ids
    IMG, VEND, IMEND, EOT = ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>"), ids_of("<|endoftext|>")

    gm = Qwen2VLForConditionalGeneration.from_pretrained(a.model_bf16, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    X.patch_visual_per_image(gm)

    class LastOnly(torch.nn.Module):   # gen_v4 와 같은 prefill 메모리 수정(탐욕 결과 동일)
        def __init__(self, m):
            super().__init__(); self.m = m; self.weight = m.weight

        def forward(self, h):
            return self.m(h[:, -1:, :])
    gm.lm_head = LastOnly(gm.lm_head)
    fm = Qwen2VLForConditionalGeneration.from_pretrained(a.model_fp32, torch_dtype=torch.float32, attn_implementation="sdpa")
    fm.model.layers = fm.model.layers[:SH.LAYER]
    fm.lm_head = None
    fm.to(dev).eval()
    cap = {}
    fm.model.layers[SH.LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    head = H.RegHead3D().to(dev).eval()
    head.load_state_dict(torch.load(a.head, map_location="cpu", weights_only=True))
    for p in list(gm.parameters()) + list(fm.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    D = int(fm.config.hidden_size)
    gt_all = {**SH.head_gt("train"), **SH.head_gt("val")}   # 보정값(카메라 광선)만 쓴다 — 정답 필드는 읽지 않는다

    r0 = items[0][1]
    sys0 = S.system_text(r0, "data")
    n_user = len(tok(S.build_user_text(r0), add_special_tokens=False)["input_ids"])
    L_ctx = 6 * TOK_PER_CAM + n_user
    Ls = dict(context=L_ctx, **{k: len(template[k]) for k in LY.ANSWER_FOLDERS})
    pos_sha = X.sha_text(json.dumps({k: template[k] for k in LY.ANSWER_FOLDERS}, sort_keys=True) + f"|ctx{L_ctx}|prev_first|v4h")
    instr = sorted({(r.get("prompt_parts") or {}).get("instruction", "") for _, r in items})
    tinfo = dict(checkpoint=str(Path(a.model_bf16).resolve()), checkpoint_sha=X.checkpoint_sha(a.model_bf16),
                 checkpoint_fp32=str(Path(a.model_fp32).resolve()), checkpoint_fp32_sha=X.checkpoint_sha(a.model_fp32),
                 head=str(Path(a.head).resolve()), head_sha256=sha_file(a.head),
                 teacher_meta_sha256=X.file_sha256(Path(a.model_bf16) / "teacher_meta.json"),
                 fold=a.teacher, n_assigned=n_assigned, generate=fdoc["assignment"][f"teacher_{a.teacher}"]["generate"],
                 fold_sha256=fdoc["sha256"], system_sha256=X.sha_text(sys0), instruction_sha256=[X.sha_text(s) for s in instr],
                 data_dir=V4_DIR, script_sha256=sha_file(__file__), layout_sha256=sha_file(LY.__file__),
                 head_module_sha256=sha_file(H.__file__), prompt_mode=X.PROMPT_MODE, answer_grammar=grammar.info,
                 generation=dict(do_sample=False, new_tokens=LY.ANSWER_TOKENS, batch=a.batch, padding_side="left", gen_dtype="bf16",
                                 hidden_dtype="fp32(18 layers, sdpa math)", image=f"{SV.IMG_W}x{SV.IMG_H} bicubic", frames="[t-1.0s, t]",
                                 constrained_decoding=AG.CONSTRAINT_NAME),
                 started=datetime.datetime.now().isoformat(timespec="seconds"))
    desc = {"context": f"현재 프레임 6 캠 영상 토큰 {6 * TOK_PER_CAM}(블록 6..11, 448×896) + user 텍스트 {n_user}(v4 지시문·명령·자차 상태)",
            "detection": "칸별 CLS·SEC·x·y·길이·폭·HEAD (21 × 8)", "tracking": "칸별 MOTION (5 × 8)",
            "motion": "칸별 1/2/3 s 변위 (30 × 8)", "map": "Map 줄 68 토큰(<free> 포함)",
            "plan": "칸별 RISK 8 + <free>DD.D 5 (지도 줄과 공유)", "action": "Intent 2 + Action 6"}
    for k in LY.FOLDERS:
        X.update_meta(root / k, dict(folder=k, L=Ls[k], hidden_dim=D, dtype="bfloat16", layer=SH.LAYER, answer_tokens=LY.ANSWER_TOKENS,
                                     positions_sha256=pos_sha, description=desc[k], format="{'hidden': (L, D) bf16, 'attn_mask': (L,) uint8}",
                                     answer_positions=(template[k] if k != "context" else None), source="teacher-generated answer (GT 아님)",
                                     created_by=TAG, prompt_mode=X.PROMPT_MODE, ego_in_prompt=True, teacher_chain_verified=True,
                                     constrained_decoding=AG.CONSTRAINT_NAME, answer_grammar_sha256=grammar.info["sha256"],
                                     teacher_version="v4H"), a.teacher, tinfo)
    X.update_meta(root / "reghead", dict(folder="reghead", L=300, hidden_dim=256, dtype="bfloat16", layer=SH.LAYER, answer_tokens=LY.ANSWER_TOKENS,
                                         positions_sha256=pos_sha, prompt_mode=X.PROMPT_MODE, constrained_decoding=AG.CONSTRAINT_NAME,
                                         answer_grammar_sha256=grammar.info["sha256"], teacher_version="v4H", created_by=TAG,
                                         format="{'hidden': (300, 256) bf16, 'attn_mask': (300,) uint8, 'decoded': (300, 23) float32}",
                                         decoded_cols=DECODED_COLS,
                                         description="v4H 3D 회귀 머리(RegHead3D) 마지막 층 쿼리 특징 + 해독 값(점수·클래스·위치·크기·방향·거리 머리·속도 머리·변위)"),
                  a.teacher, tinfo)
    idx_dir = root / "_index"; idx_dir.mkdir(parents=True, exist_ok=True)
    idx_path = idx_dir / (f"teacher_{a.teacher}.jsonl" if sk is None else f"teacher_{a.teacher}.shard{sk}of{sn}.jsonl")  # 수정(2026-12-03): v4H 캐시 GPU 분할
    index = X.read_index(idx_path)
    todo = [(p, r) for p, r in items if r["token"] not in index]
    print(f"[v4H cache] teacher_{a.teacher} 배정 {n_assigned} (이번 {len(items)}) 완료 {len(items) - len(todo)} 할 일 {len(todo)} | L {Ls} | -> {root}", flush=True)
    fidx = open(idx_path, "a")
    t0, done, n_fail = time.time(), 0, 0
    gen_kw = dict(do_sample=False, min_new_tokens=LY.ANSWER_TOKENS, max_new_tokens=LY.ANSWER_TOKENS,
                  eos_token_id=[IMEND, EOT], pad_token_id=tok.pad_token_id, use_cache=True)
    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        texts, imgs = [], []
        for _, r in chunk:
            if S.system_text(r, "data") != sys0:
                raise RuntimeError(f"{r['token']}: system 문장이 표본마다 다르다")
            n_img = 6 * (len(r["cams_past"]) + 1)
            if n_img != 12:
                raise RuntimeError(f"{r['token']}: 영상 {n_img} != 12")
            texts.append(proc.apply_chat_template(S.build_messages(sys0, S.build_user_text(r), n_img), tokenize=False, add_generation_prompt=True))
            imgs += SV.load_images_v4(r)
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        enc = {k: v.to(dev) for k, v in enc.items()}
        P = enc["input_ids"].shape[1]
        torch.cuda.synchronize(); tg0 = time.time()
        with torch.no_grad():
            out = gm.generate(**{**enc, "pixel_values": enc["pixel_values"].to(torch.bfloat16)}, **gen_kw,
                              logits_processor=LogitsProcessorList([AG.make_logits_processor(grammar, P, len(chunk))]))
        gen = out[:, P:]
        torch.cuda.synchronize(); t_gen = time.time() - tg0; tf0 = time.time()
        if gen.shape[1] != LY.ANSWER_TOKENS:
            raise RuntimeError(f"생성 길이 {gen.shape[1]} != {LY.ANSWER_TOKENS}")
        full = torch.cat([enc["input_ids"], gen], 1)
        am = torch.cat([enc["attention_mask"], torch.ones_like(gen)], 1)
        per = [int(t * h * w) for t, h, w in enc["image_grid_thw"].tolist()]
        for j in range(len(chunk)):   # fp32 순전파는 표본 하나씩(SDPA math 의 L² 메모리)
            r = chunk[j][1]
            pv = enc["pixel_values"][sum(per[:12 * j]):sum(per[:12 * (j + 1)])]
            b1 = dict(input_ids=full[j:j + 1], attention_mask=am[j:j + 1], pixel_values=pv, image_grid_thw=enc["image_grid_thw"][12 * j:12 * (j + 1)])
            with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
                S.lm_forward(fm, b1, "mrope")
                Hh = cap["h"][0]
                ctx_pos, (ua, ub) = LY.context_positions(full[j, :P].tolist(), IMG, VEND, IMEND, range(6, 12))
                if len(ctx_pos) != L_ctx:
                    raise RuntimeError(f"{r['token']}: context {len(ctx_pos)} != {L_ctx}")
                if tok.decode(full[j, ua:ub].tolist()) != S.build_user_text(r):
                    raise RuntimeError(f"{r['token']}: context 텍스트 구간이 user 텍스트와 다르다")
                feats = H.current_frame_feats(cap["h"], full[j:j + 1], IMG)
                rays = torch.from_numpy(SH.rays_for(r, gt_all[r["token"]]))[None].to(dev)
                outs = head(feats, rays)
            hs = {"context": Hh[ctx_pos]}
            for k in LY.ANSWER_FOLDERS:
                hs[k] = Hh[[P + q for q in template[k]]]
            dec = decoded_array(H.decode(outs, 0))
            qf = outs[-1]["q"][0]
            if not (np.isfinite(dec).all() and bool(torch.isfinite(qf).all()) and all(bool(torch.isfinite(v).all()) for v in hs.values())):
                raise FloatingPointError(f"{r['token']}: 비유한 은닉·머리 출력 — 원인 진단 필요(건너뛰지 않음)")
            for k in LY.FOLDERS:
                v = hs[k].to("cpu", torch.bfloat16).contiguous()
                if tuple(v.shape) != (Ls[k], D):
                    raise RuntimeError(f"{r['token']} {k}: {tuple(v.shape)}")
                X.atomic_torch_save({"hidden": v, "attn_mask": torch.ones(Ls[k], dtype=torch.uint8)}, root / k / f"{r['token']}.pt")
            X.atomic_torch_save({"hidden": qf.to("cpu", torch.bfloat16).contiguous(), "attn_mask": torch.ones(300, dtype=torch.uint8),
                                 "decoded": torch.from_numpy(dec)}, root / "reghead" / f"{r['token']}.pt")
            e = dict(token=r["token"], teacher=a.teacher, part=chunk[j][0], scene_token=r["scene_token"])
            e.update(X.analyse_answer(tok, gen[j].tolist(), template, grammar))
            e.update(fwd_gen_agree=None, unconstrained_agree=None, would_end_after=None, gen_ids=gen[j].tolist(),
                     reghead_n_ge_0p3=int((dec[:, 0] >= 0.3).sum()), reghead_score_max=float(dec[:, 0].max()))
            fidx.write(json.dumps(e, ensure_ascii=False) + "\n"); fidx.flush(); os.fsync(fidx.fileno())
            done += 1; n_fail += int(e["parse_failure"])
            if not e["layout_ok"]:
                raise RuntimeError(f"{r['token']}: layout_bad (grammar_ok={e['grammar_ok']}, parse={e['parse_error']}) — 원인 확인 전 진행 금지")
        el = time.time() - t0
        print(f"  [{s + len(chunk)}/{len(todo)}] {el / max(done, 1):.2f}s/표본 (이 배치 생성 {t_gen:.0f}s · 순전파+머리+저장 {time.time() - tf0:.0f}s) 파싱실패 {n_fail} peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB "
              f"ETA {(len(todo) - done) * el / max(done, 1) / 3600:.2f}h", flush=True)
    fidx.close()
    index = X.read_index(idx_path)
    mine = [index[r["token"]] for _, r in items if r["token"] in index]
    summ = dict(n_done=len(mine), n_parse_failure=sum(e["parse_failure"] for e in mine), n_layout_bad=sum(not e["layout_ok"] for e in mine),
                n_grammar_bad=sum(not e["grammar_ok"] for e in mine), finished=datetime.datetime.now().isoformat(timespec="seconds"))
    if sk is not None:   # 수정(2026-12-03): v4H 캐시 GPU 분할 — 교사 단위 요약·finished 는 finalize 가 쓴다
        summ = {f"shard{sk}of{sn}": summ}
    for k in LY.FOLDERS + ("reghead",):
        X.update_meta(root / k, dict(folder=k, L=(300 if k == "reghead" else Ls[k]), hidden_dim=(256 if k == "reghead" else D), layer=SH.LAYER,
                                     answer_tokens=LY.ANSWER_TOKENS, positions_sha256=pos_sha, prompt_mode=X.PROMPT_MODE,
                                     constrained_decoding=AG.CONSTRAINT_NAME, answer_grammar_sha256=grammar.info["sha256"]),
                      a.teacher, {**tinfo, **summ})
    print(f"DONE teacher_{a.teacher} 이번 {done} ({time.time() - t0:.0f}s) | {summ}", flush=True)


if __name__ == "__main__":
    main()
