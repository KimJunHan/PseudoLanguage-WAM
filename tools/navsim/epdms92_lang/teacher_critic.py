# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 (c) 교사(Qwen2-VL-2B, QA→SFT 병합) 비평가 — 후보 궤적의 교사 조건부 로그우도.
"""docs/navsim_epdms92_lang_20261130.md §3. 기존 소스 무수정(extract_teacher_cache_navsim·sft_common 도우미를 import).
token 마다: 교사 캐시를 만든 것과 같은 프롬프트(system + 직전·현재 전방 3 캠 + user 텍스트) + 교사가 이미 생성한 답의 앞 541 토큰
(Objects·Map·Intent·'Action: ' 까지 — 교사 자신의 장면 서술)을 접두로 두고, 후보 48 개(3 시드 × 16)의 4 s 궤적을 NAVSIM 행동 코드북
(K 2,045)으로 8 토큰화해 행동 어휘로 제한한 로그우도 log p(a_1..8 | 영상, 명령, 자차, 교사 서술) 을 잰다(문법상 Action 칸에는 행동 토큰만 허용).
접두는 한 번만 순전파(KV 캐시) → 후보 48 개는 캐시를 복제해 8 토큰만 순전파. --check_full N: 처음 N token 은 전체 순전파 값과 대조(허용 오차 넘으면 중단).
교차 적합: token 마다 캐시 색인의 교사(자기를 학습하지 않은 교사)만 쓴다 — 다른 교사 몫은 건너뛰는 것이 아니라 다른 프로세스(--teacher)가 맡는다.
GPU 정책: CUDA_VISIBLE_DEVICES 필수(GPU0 거부 — sft_common.require_gpu_env), 승인 스위치 EPDMS92_LANG_CRITIC_APPROVED=1, STOP 파일.
사용(승인 뒤): CUDA_VISIBLE_DEVICES=3 EPDMS92_LANG_CRITIC_APPROVED=1 python tools/navsim/epdms92_lang/teacher_critic.py --teacher A \
        --inputs results/navsim_epdms92_lang_20261130/critic/inputs_chain.npz --out results/navsim_epdms92_lang_20261130/critic/chain_A
CPU 스모크: CUDA_VISIBLE_DEVICES="" ... --device cpu --max_tokens 1 --check_full 1 --dtype fp32
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
import navsim_teacher_common as NT  # noqa: E402
import navsim_sft_common as NS  # noqa: E402
import laq_cache_layout_navsim as LN  # noqa: E402
from sft_common import (base_of, build_messages, build_user_text, embed_inputs, load_images, load_meta, make_processor,  # noqa: E402
                        position_ids_for, require_gpu_env, system_text)

MODELS = {"A": "/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/navsim_merged_foldA_qa",
          "B": "/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/navsim_merged_foldB_qa"}
CB_DIR = "/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_codebook_20261019"
N_IMG = 2 * LN.NUM_CAMS
N_ACT = 8


def e2t(xy):
    """ego (x 전방, y 왼쪽) → 교사 프레임 (x 오른쪽, y 전방)."""
    return np.stack([-xy[..., 1], xy[..., 0]], -1)


def gt_records(frames, gt_dir):
    want, out = set(frames), {}
    for fname in NS.NAVSIM_SPLIT_FILES.values():
        with open(os.path.join(gt_dir, fname)) as fh:
            for ln in fh:
                i = ln.find('"token": "')
                t = ln[i + 10:i + 26]
                if t in want:
                    r = json.loads(ln)
                    assert r["token"] == t
                    out[t] = {k: r[k] for k in ("token", "log_name", "cams", "cams_prev", "prev_available", "prompt", "prompt_parts",
                                                "command", "ego_status") if k in r}
    miss = want - set(out)
    if miss:
        raise RuntimeError(f"GT 입력 레코드 없음 {len(miss)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["A", "B"], required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt_dir", default=NS.NAVSIM_GT_DIR)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=0)
    ap.add_argument("--check_full", type=int, default=8)
    ap.add_argument("--tol", type=float, default=0.05, help="전체 순전파 대비 토큰 로그우도 최대 절대차(bf16 기본)")
    ap.add_argument("--save_every", type=int, default=500)
    a = ap.parse_args()
    if a.device != "cpu" and os.environ.get("EPDMS92_LANG_CRITIC_APPROVED") != "1":
        raise SystemExit("[거부] GPU 실행은 사용자 승인 뒤 EPDMS92_LANG_CRITIC_APPROVED=1 로만")
    dev = require_gpu_env(allow_cpu=(a.device == "cpu"))
    import torch
    from transformers import Qwen2VLForConditionalGeneration
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    stop = os.path.join(a.out, "STOP")
    cb = NT.configure(os.path.join(CB_DIR, "navsim_action_codebook.npz"), os.path.join(CB_DIR, "navsim_intent_thresholds.json"))

    Z = np.load(a.inputs)
    sel = np.where(Z["teacher"] == a.teacher)[0][a.shard::a.num_shards]
    if a.max_tokens:
        sel = sel[:a.max_tokens]
    frames = Z["frame_tokens"][sel].astype(str)
    recs = gt_records(frames, a.gt_dir)
    # 이미 저장된 조각은 재개(같은 입력·교사·샤드인지 meta 대조)
    meta_p = os.path.join(a.out, f"meta_s{a.shard}of{a.num_shards}.json")
    run_meta = dict(teacher=a.teacher, model=MODELS[a.teacher], inputs=os.path.abspath(a.inputs), shard=a.shard, num_shards=a.num_shards,
                    dtype=a.dtype, attn=a.attn, n=int(len(sel)), codebook=CB_DIR)
    if os.path.exists(meta_p):
        old = json.load(open(meta_p))
        if {k: old.get(k) for k in run_meta} != run_meta:
            raise SystemExit(f"[거부] 기존 출력 meta 가 다르다: {meta_p}")
    json.dump(run_meta, open(meta_p, "w"), indent=1)
    done = set()
    for f in sorted(os.listdir(a.out)):
        if f.startswith(f"part_s{a.shard}of{a.num_shards}_") and f.endswith(".npz"):
            done |= set(np.load(os.path.join(a.out, f))["tokens"].astype(str))

    meta = load_meta(MODELS[a.teacher])
    proc = make_processor(MODELS[a.teacher], meta["pixels"])
    tok = proc.tokenizer
    act_ids = np.array(tok.convert_tokens_to_ids([f"<action_{k}>" for k in range(cb.K)]))
    assert len(set(act_ids.tolist())) == cb.K and (act_ids != tok.unk_token_id).all()
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODELS[a.teacher], torch_dtype=dt, attn_implementation=a.attn)
    model.to("cpu" if dev == "cpu" else "cuda").eval()
    base = base_of(model)
    device = next(model.parameters()).device
    A_ID = torch.as_tensor(act_ids, device=device)
    inv = {int(t): k for k, t in enumerate(act_ids)}

    def restricted_logp(h, tgt_ids):
        lg = base.lm_head(h).float()[..., A_ID]               # (..., K)
        lp = torch.log_softmax(lg, -1)
        return lp.gather(-1, tgt_ids[..., None])[..., 0]

    buf_t, buf_lp, buf_rec = [], [], []
    t0, n_new, n_chk, max_diff = time.time(), 0, 0, 0.0
    part_k = len([f for f in os.listdir(a.out) if f.startswith(f"part_s{a.shard}of{a.num_shards}_")])

    def flush():
        nonlocal buf_t, buf_lp, buf_rec, part_k
        if buf_t:
            np.savez(os.path.join(a.out, f"part_s{a.shard}of{a.num_shards}_{part_k:04d}.npz"), tokens=np.array(buf_t),
                     logp=np.stack(buf_lp), rec_err=np.stack(buf_rec))
            part_k += 1
            buf_t, buf_lp, buf_rec = [], [], []

    for j, i in enumerate(sel):
        if os.path.exists(stop):
            print("[STOP] 파일 발견 — 저장 후 종료", flush=True)
            break
        tk = str(Z["tokens"][i])
        if tk in done:
            continue
        r = recs[str(Z["frame_tokens"][i])]
        gen = Z["gen_ids"][i]
        if not all(int(g) in inv for g in gen[-N_ACT:]):
            raise RuntimeError(f"{tk}: 교사 답 끝 8 토큰이 행동 토큰이 아니다")
        # 후보 → 행동 토큰(교사 프레임, 코드북 폐루프 최근접) + 복원 오차
        cand_t = e2t(Z["cand"][i].astype(np.float64))      # (48,8,2)
        toks, rec = zip(*[cb.tokenize(c) for c in cand_t])
        rec_err = np.linalg.norm(np.stack(rec) - cand_t, axis=-1).mean(-1)
        own = [inv[int(g)] for g in gen[-N_ACT:]]
        ids = np.array([[act_ids[k] for k in t] for t in list(toks) + [own]])   # (49,8), 마지막 = 교사 자신
        text = proc.apply_chat_template(build_messages(system_text(r, meta["system"]), build_user_text(r), N_IMG), tokenize=False,
                                        add_generation_prompt=True)
        enc = proc(text=[text], images=load_images(r, True, "prev_first", LN.NUM_CAMS), return_tensors="pt")
        P = enc["input_ids"].shape[1]
        full = torch.cat([enc["input_ids"], torch.as_tensor(gen[None], dtype=enc["input_ids"].dtype)], 1).to(device)
        am = torch.ones_like(full)
        pv = enc["pixel_values"].to(device, dt); g = enc["image_grid_thw"].to(device)
        pos = position_ids_for(model, full, g, am, "mrope")      # (3,1,L)
        emb = embed_inputs(model, full, pv, g)
        Lp = P + gen.shape[0] - N_ACT
        o1 = base.model(input_ids=None, inputs_embeds=emb[:, :Lp], attention_mask=am[:, :Lp], position_ids=pos[..., :Lp],
                        use_cache=True, return_dict=True)
        C = ids.shape[0]
        cache = o1.past_key_values
        cache.batch_repeat_interleave(C)
        cid = torch.as_tensor(ids, device=device)
        e2 = base.model.embed_tokens(cid[:, :-1])
        o2 = base.model(input_ids=None, inputs_embeds=e2, attention_mask=torch.ones(C, Lp + N_ACT - 1, dtype=am.dtype, device=device),
                        position_ids=pos[..., Lp:Lp + N_ACT - 1].expand(3, C, N_ACT - 1), past_key_values=cache, use_cache=True,
                        return_dict=True)
        h = torch.cat([o1.last_hidden_state[:, -1:].expand(C, 1, -1), o2.last_hidden_state], 1)   # (C,8,D)
        tgt = torch.as_tensor(np.vectorize(inv.get)(ids), device=device)
        lp = restricted_logp(h, tgt).cpu().numpy()                 # (C,8)
        if n_chk < a.check_full:   # 전체 순전파 대조: 교사 자신 + 후보 0
            for c in (C - 1, 0):
                seq = torch.cat([full[:, :Lp], cid[c:c + 1]], 1)
                posf = position_ids_for(model, seq, g, torch.ones_like(seq), "mrope")
                of = base.model(input_ids=None, inputs_embeds=embed_inputs(model, seq, pv, g), attention_mask=torch.ones_like(seq),
                                position_ids=posf, use_cache=False, return_dict=True)
                lpf = restricted_logp(of.last_hidden_state[0, Lp - 1:Lp - 1 + N_ACT], tgt[c]).cpu().numpy()
                dmax = float(np.abs(lpf - lp[c]).max()); max_diff = max(max_diff, dmax)
                if dmax > a.tol:
                    raise RuntimeError(f"{tk} 후보 {c}: 캐시 경로 대 전체 순전파 차 {dmax:.4f} > {a.tol} — 원인 확인 전 진행 금지")
            n_chk += 1
        buf_t.append(tk); buf_lp.append(lp.astype(np.float32)); buf_rec.append(rec_err.astype(np.float32))
        n_new += 1
        if len(buf_t) >= a.save_every:
            flush()
        if n_new % 50 == 0 or n_new <= 3:
            el = time.time() - t0
            print(f"[{j + 1}/{len(sel)}] {el / n_new:.2f}s/token, 대조 {n_chk} 최대차 {max_diff:.4f}, 복원 오차 중앙 {np.median(rec_err):.3f} m, "
                  f"교사 자신 logp {lp[-1].sum():.2f} 후보 평균 {lp[:-1].sum(1).mean():.2f}", flush=True)
    flush()
    print(f"CRITIC_DONE 새 {n_new} ({time.time() - t0:.0f}s), 대조 {n_chk} 최대차 {max_diff:.4f}", flush=True)


if __name__ == "__main__":
    main()
