# 수정(2026-12-04): 센서 감독 교사 v4HS 캐시 — 속도 근본 수정(사용자 12-04 "1-3번진행하자" ①): extract_cache_v4hs_A.py 사본에 묶음 접두 순전파
#   (같은 길이 표본끼리 묶음 → 채움 없음, fp32·SDPA math·TF32 없음 그대로). 사용자 12-04 "성능 절대 떨어지면안된다" → bf16 금지.
#   묶음 1 이면 extract_cache_v4hs_A.py 와 같은 계산. 검증 = tools/teacher_v4hs/verify_cache_bf16_v4hs.py(묶음 vs 표본 하나).
# 수정(2026-12-03): 교사 v4H 캐시 — 추론 경량 선택 A(사용자 12-03 22시대 "A로 진행하자"). 새 파일, extract_cache_v4h.py 는 그대로 둔다.
"""추론 때 Qwen 교사는 18 층까지 순전파 1 번만 돈다(답 생성 없음) → 학생 캐시도 같은 것만 만든다.
표본마다(2-fold 배정 그대로: 교사 A → train.B + val.B, B → train.A + val.A):
  1) 프롬프트 = v4H SFT 와 같은 입력(system data, v4 지시문·명령·자차 상태, 6 캠 × [t−1.0 s, t] = 12 장, bicubic 896×448),
     add_generation_prompt=True(종전 추출기와 같은 접두). 정답 관련 필드는 먼저 지운다.
  2) fp32 병합본 앞 18 층(layers[17] 출력, norm 전) 순전파 — 접두만(답 토큰 없음), SDPA math, 표본 하나씩(패딩 없음).
     인과 어텐션이라 접두 위치의 은닉 상태는 뒤에 붙는 답과 무관 → 종전 추출기의 context 와 fp32 허용오차 안에서 같다(스모크로 확인).
  3) 폴더 2 개만: context(현재 프레임 6 캠 영상 토큰 6 × 512 + user 텍스트, bf16), reghead(같은 18 층 특징 → RegHead3D).
     답 폴더(detection·tracking·motion·map·plan·action)는 의도적으로 없다 — _meta 에 기록.
  4) 색인: 분할 _index/teacher_<T>.shard<k>of<N>.jsonl(또는 teacher_<T>.jsonl) — token·teacher·part·scene_token·layout_ok(context 위치
     검사 통과)·constrained_decoding="none_prefix_only_A"(생성 안 함; 종전 학생 로더의 answer_grammar_v1 검사는 v4H 용 사본에서 바꿔야 함).
사용: python tools/teacher_v4h/extract_cache_v4h_A.py --teacher B --model_fp32 <merged_B_fp32> --head <sft_B/final/reghead.pt>
        [--out_root .../laq_cache_v4h] [--shard k/N] [--max_samples 20]"""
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
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4h"))  # 수정(2026-12-03): 센서 감독 교사 v4HS — 사본 위치에서 v4H 모듈(무수정) 찾기
import extract_teacher_cache_v2 as X  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import sft_v4h as SH  # noqa: E402
import head_v4h as H  # noqa: E402
from extract_cache_v4h import DECODED_COLS, STRIP, TOK_PER_CAM, decoded_array, OUT_DEFAULT, V4_DIR  # noqa: E402

TAG = "수정(2026-12-03): 센서 감독 교사 v4HS 캐시 선택 A(접두 순전파 1 번: context 선택 층 + reghead 18 층)"
OPTION = "inference_light_A"
CONSTRAINT = "none_prefix_only_A"
FOLDERS_A = ("context", "reghead")
ABSENT = ("detection", "tracking", "motion", "map", "plan", "action")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["A", "B"], required=True)
    ap.add_argument("--model_fp32", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out_root", default=OUT_DEFAULT)
    ap.add_argument("--shard", default=None, help="k/N 연속 구간(서로소)")
    ap.add_argument("--max_samples", type=int, default=0, help="스모크 전용")
    ap.add_argument("--max_vram_gb", type=float, default=30.0)
    ap.add_argument("--dtype", choices=["fp32"], default="fp32")  # 수정(2026-12-04): v4HS 캐시 속도 — 사용자 12-04 "성능 절대 떨어지면안된다": bf16 금지, fp32(TF32 없음)만
    ap.add_argument("--batch", type=int, default=4)  # 수정(2026-12-04): v4HS 캐시 속도 — 같은 길이 표본만 한 묶음
    ap.add_argument("--context_layer", type=int, default=SH.LAYER,
                    help="context 폴더 층(layers[k-1] 출력, norm 전). 수정(2026-12-03): train 탐침으로 고른 층(docs/teacher_v4h_layer_select_prereg_20261203.md); reghead 는 18 층 고정")
    a = ap.parse_args()
    root = Path(a.out_root).resolve()
    if root.name == "laq_cache" or root == Path(X.OUT_ROOT).resolve() or "laq_cache_v4hs" not in root.name:  # 수정(2026-12-03): 센서 감독 교사 v4HS — v4HS 새 폴더만
        raise SystemExit(f"[거부] 출력 {root} — 새 폴더(이름에 laq_cache_v4h)만 허용, 기존 laq_cache 덮어쓰기 금지")
    dev = S.require_gpu_env()
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / tot), 0)
    LY.TOKENS_PER_CAM = TOK_PER_CAM

    meta32 = S.load_meta(a.model_fp32)
    fdoc, _ = S.load_fold_split(S.FOLD_FILE)
    f_ = meta32.get("fold") or {}
    if f_.get("fold") != a.teacher or f_.get("fold_sha256") != fdoc["sha256"] or meta32.get("pixels") != SV.PIXELS:
        raise SystemExit(f"[거부] 병합 교사 meta 가 교사 {a.teacher}·분할·화소와 다르다: {f_} {meta32.get('pixels')}")
    items, fdoc, _ = X.assigned_records(Path(V4_DIR), S.FOLD_FILE, a.teacher)
    n_assigned = len(items)
    sk = sn = None
    if a.shard:
        sk, sn = (int(x) for x in a.shard.split("/"))
        if not (0 <= sk < sn):
            raise SystemExit(f"--shard {a.shard}")
        per = -(-len(items) // sn)
        items = items[sk * per:(sk + 1) * per]
    if a.max_samples:
        items = items[:a.max_samples]
    items = [(p, {k: v for k, v in r.items() if k not in STRIP}) for p, r in items]

    proc = AutoProcessor.from_pretrained(a.model_fp32, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    tok = proc.tokenizer
    if len(tok) != meta32["vocab_after"]:
        raise SystemExit(f"토크나이저 {len(tok)} != 학습 {meta32['vocab_after']}")
    ids_of = tok.convert_tokens_to_ids
    IMG, VEND, IMEND = ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>")

    DT = torch.bfloat16 if a.dtype == "bf16" else torch.float32  # 수정(2026-12-04): v4HS 캐시 속도
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    fm = Qwen2VLForConditionalGeneration.from_pretrained(a.model_fp32, torch_dtype=DT, attn_implementation="sdpa")
    CL = a.context_layer   # 수정(2026-12-03): context 층 선택 — 순전파는 max(CL, 18) 층까지
    if not (1 <= CL <= fm.config.num_hidden_layers):
        raise SystemExit(f"--context_layer {CL}")
    fm.model.layers = fm.model.layers[:max(CL, SH.LAYER)]
    fm.lm_head = None
    fm.to(dev).eval()
    cap = {}
    fm.model.layers[SH.LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    fm.model.layers[CL - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("c", o[0]))
    head = H.RegHead3D().to(dev).eval()
    head.load_state_dict(torch.load(a.head, map_location="cpu", weights_only=True))
    for p in list(fm.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    D = int(fm.config.hidden_size)
    gt_all = {**SH.head_gt("train"), **SH.head_gt("val")}   # 보정값(카메라 광선)만 쓴다

    r0 = items[0][1]
    sys0 = S.system_text(r0, "data")
    n_user = len(tok(S.build_user_text(r0), add_special_tokens=False)["input_ids"])
    L_ctx = 6 * TOK_PER_CAM + n_user
    pos_sha = X.sha_text(f"ctx{L_ctx}|prev_first|v4hs|prefix_only_A" + ("" if CL == SH.LAYER else f"|ctxlayer{CL}"))
    instr = sorted({(r.get("prompt_parts") or {}).get("instruction", "") for _, r in items})
    tinfo = dict(checkpoint_fp32=str(Path(a.model_fp32).resolve()), checkpoint_fp32_sha=X.checkpoint_sha(a.model_fp32),
                 head=str(Path(a.head).resolve()), head_sha256=sha_file(a.head),
                 teacher_meta_sha256=X.file_sha256(Path(a.model_fp32) / "teacher_meta.json"),
                 fold=a.teacher, n_assigned=n_assigned, generate=fdoc["assignment"][f"teacher_{a.teacher}"]["generate"],
                 fold_sha256=fdoc["sha256"], system_sha256=X.sha_text(sys0), instruction_sha256=[X.sha_text(s) for s in instr],
                 data_dir=V4_DIR, script_sha256=sha_file(__file__), layout_sha256=sha_file(LY.__file__),
                 head_module_sha256=sha_file(H.__file__), prompt_mode=X.PROMPT_MODE,
                 forward=dict(answer_generated=False, hidden_dtype=(f"{a.dtype}(layers ≤ max(ctx,18), sdpa " + ("default kernel" if a.dtype == "bf16" else "math") + "), head fp32"),
                              batch=a.batch, padding="none(same-length batches)", inference_path_same_as_cache=True,
                              image=f"{SV.IMG_W}x{SV.IMG_H} bicubic", frames="[t-1.0s, t]", add_generation_prompt=True),
                 started=datetime.datetime.now().isoformat(timespec="seconds"))
    common = dict(dtype="bfloat16", positions_sha256=pos_sha, prompt_mode=X.PROMPT_MODE, ego_in_prompt=True,
                  teacher_version="v4HS", created_by=TAG, cache_option=OPTION, constrained_decoding=CONSTRAINT,
                  folders_present=list(FOLDERS_A), answer_folders_absent=list(ABSENT),
                  absent_reason="추론 경량 선택 A(사용자 12-03): 추론 때 교사는 18 층 접두 순전파 1 번만, 답 생성 없음 → 답 폴더는 의도적으로 만들지 않음")
    X.update_meta(root / "context", dict(folder="context", L=L_ctx, hidden_dim=D, layer=CL, **common,
                                         description=f"현재 프레임 6 캠 영상 토큰 {6 * TOK_PER_CAM}(블록 6..11, 448×896) + user 텍스트 {n_user}",
                                         format="{'hidden': (L, D) bf16, 'attn_mask': (L,) uint8}", source="teacher prefix forward (GT 아님)"),
                  a.teacher, tinfo)
    X.update_meta(root / "reghead", dict(folder="reghead", L=300, hidden_dim=256, layer=SH.LAYER, **common,
                                         format="{'hidden': (300, 256) bf16, 'attn_mask': (300,) uint8, 'decoded': (300, 23) float32}",
                                         decoded_cols=DECODED_COLS,
                                         description="v4H 3D 회귀 머리 마지막 층 쿼리 특징 + 해독 값(점수·클래스·위치·크기·방향·거리 머리·속도 머리·변위)"),
                  a.teacher, tinfo)
    idx_dir = root / "_index"; idx_dir.mkdir(parents=True, exist_ok=True)
    idx_path = idx_dir / (f"teacher_{a.teacher}.jsonl" if sk is None else f"teacher_{a.teacher}.shard{sk}of{sn}.jsonl")
    index = X.read_index(idx_path)
    todo = [(p, r) for p, r in items if r["token"] not in index]
    print(f"[v4HS cache AB] teacher_{a.teacher} 배정 {n_assigned} (이번 {len(items)}) 완료 {len(items) - len(todo)} 할 일 {len(todo)} | L_ctx {L_ctx} | -> {root}", flush=True)
    fidx = open(idx_path, "a")
    t0, done, t_wait = time.time(), 0, 0.0

    def prep(r):   # CPU 쪽(영상 읽기·크기 변환·토큰화) — 다음 표본을 스레드로 미리 준비(결과 동일, GPU 와 겹치기만)
        if S.system_text(r, "data") != sys0:
            raise RuntimeError(f"{r['token']}: system 문장이 표본마다 다르다")
        n_img = 6 * (len(r["cams_past"]) + 1)
        if n_img != 12:
            raise RuntimeError(f"{r['token']}: 영상 {n_img} != 12")
        text = proc.apply_chat_template(S.build_messages(sys0, S.build_user_text(r), n_img), tokenize=False, add_generation_prompt=True)
        return proc(text=[text], images=SV.load_images_v4(r), return_tensors="pt")

    from concurrent.futures import ThreadPoolExecutor   # 수정(2026-12-04): v4HS 캐시 속도 — 묶음 순전파
    pool = ThreadPoolExecutor(4)
    B = max(1, a.batch)
    chunks = [todo[k:k + B] for k in range(0, len(todo), B)]
    futs = [pool.submit(lambda c: [prep(r) for _, r in c], c) for c in chunks[:2]]
    from torch.nn.attention import SDPBackend as _SB
    kern = [_SB.MATH] if a.dtype == "fp32" else [_SB.FLASH_ATTENTION, _SB.EFFICIENT_ATTENTION, _SB.MATH]
    for ci_, ch in enumerate(chunks):
        tw = time.time(); encs = futs[ci_].result(); t_wait += time.time() - tw
        if ci_ + 2 < len(chunks):
            futs.append(pool.submit(lambda c: [prep(r) for _, r in c], chunks[ci_ + 2]))
        futs[ci_] = None
        groups = {}
        for j, e in enumerate(encs):                    # 같은 길이끼리만 묶는다(채움 없음 — 표본 하나 계산과 같은 입력)
            groups.setdefault(int(e["input_ids"].shape[1]), []).append(j)
        res = [None] * len(ch)
        for _, js in groups.items():
            b1 = dict(input_ids=torch.cat([encs[j]["input_ids"] for j in js]).to(dev),
                      attention_mask=torch.cat([encs[j]["attention_mask"] for j in js]).to(dev),
                      pixel_values=torch.cat([encs[j]["pixel_values"] for j in js]).to(dev, DT),
                      image_grid_thw=torch.cat([encs[j]["image_grid_thw"] for j in js]).to(dev))
            ids = b1["input_ids"]
            with torch.no_grad(), sdpa_kernel(kern):
                S.lm_forward(fm, b1, "mrope")
                feats = H.current_frame_feats(cap["h"], ids, IMG).float()
                rays = torch.stack([torch.from_numpy(SH.rays_for(ch[j][1], gt_all[ch[j][1]["token"]])) for j in js]).to(dev)
                outs = head(feats, rays)
            for bb, j in enumerate(js):
                r = ch[j][1]
                ctx_pos, (ua, ub) = LY.context_positions(ids[bb].tolist(), IMG, VEND, IMEND, range(6, 12))
                if len(ctx_pos) != L_ctx:
                    raise RuntimeError(f"{r['token']}: context {len(ctx_pos)} != {L_ctx}")
                if tok.decode(ids[bb, ua:ub].tolist()) != S.build_user_text(r):
                    raise RuntimeError(f"{r['token']}: context 텍스트 구간이 user 텍스트와 다르다")
                res[j] = (cap["c"][bb][ctx_pos].float(), decoded_array(H.decode(outs, bb)), outs[-1]["q"][bb])
        for j, (part, r) in enumerate(ch):
            ctx, dec, qf = res[j]
            if not (np.isfinite(dec).all() and bool(torch.isfinite(qf).all()) and bool(torch.isfinite(ctx).all())):
                raise FloatingPointError(f"{r['token']}: 비유한 은닉·머리 출력 — 원인 진단 필요(건너뛰지 않음)")
            v = ctx.to("cpu", torch.bfloat16).contiguous()
            if tuple(v.shape) != (L_ctx, D):
                raise RuntimeError(f"{r['token']} context: {tuple(v.shape)}")
            X.atomic_torch_save({"hidden": v, "attn_mask": torch.ones(L_ctx, dtype=torch.uint8)}, root / "context" / f"{r['token']}.pt")
            X.atomic_torch_save({"hidden": qf.to("cpu", torch.bfloat16).contiguous(), "attn_mask": torch.ones(300, dtype=torch.uint8),
                                 "decoded": torch.from_numpy(dec)}, root / "reghead" / f"{r['token']}.pt")
            e = dict(token=r["token"], teacher=a.teacher, part=part, scene_token=r["scene_token"], layout_ok=True, context_len=L_ctx,
                     constrained_decoding=CONSTRAINT, cache_option=OPTION, forward_dtype=a.dtype,
                     reghead_n_ge_0p3=int((dec[:, 0] >= 0.3).sum()), reghead_score_max=float(dec[:, 0].max()))
            fidx.write(json.dumps(e, ensure_ascii=False) + "\n"); fidx.flush(); os.fsync(fidx.fileno())
            done += 1
        if done % 40 < B or done == len(todo):
            el = time.time() - t0
            print(f"  [{done}/{len(todo)}] {el / done:.2f}s/표본 (CPU 준비 대기 {t_wait / done:.2f}s) peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB "
                  f"ETA {(len(todo) - done) * el / done / 3600:.2f}h", flush=True)
    fidx.close(); pool.shutdown()
    index = X.read_index(idx_path)
    mine = [r["token"] for _, r in items if r["token"] in index]
    summ = dict(n_done=len(mine), finished=datetime.datetime.now().isoformat(timespec="seconds"))
    if sk is not None:
        summ = {f"shard{sk}of{sn}": summ}
    for k, L, Dk, ly in (("context", L_ctx, D, CL), ("reghead", 300, 256, SH.LAYER)):
        X.update_meta(root / k, dict(folder=k, L=L, hidden_dim=Dk, layer=ly, **common), a.teacher, {**tinfo, **summ})
    print(f"DONE teacher_{a.teacher} 이번 {done} ({time.time() - t0:.0f}s) | {summ}", flush=True)


if __name__ == "__main__":
    main()
