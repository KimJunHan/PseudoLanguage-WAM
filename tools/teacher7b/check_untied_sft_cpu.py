# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 7B(lm_head 비묶음)에서 지금 SFT·병합 코드가 새 특수 토큰을 제대로 다루는지 CPU 시험.
"""배경: 2B 는 tie_word_embeddings=True 라 sft_common.build_peft 의 trainable_token_indices={"embed_tokens": 새 id} 가
lm_head 의 새 행까지 함께 학습한다(같은 텐서). 7B 는 False → lm_head 새 행이 (a) 학습되지 않고 (b) resize 때 무작위 초기화된 채 남으며
(c) merge_teacher_lora.py 는 병합 때 다시 resize 하므로 그 무작위 값이 학습 때와 달라질 수 있다.

시험(작은 무작위 Qwen2-VL, 층 2·은닉 64, tie=True/False 두 경우, sft_common 의 실제 함수 그대로):
  T1 현재 코드(build_peft): lm_head 새 행에 기울기가 흐르는가(학습 파라미터에 포함되는가)
  T2 현재 코드: 같은 씨드로 두 번 resize 했을 때 lm_head 새 행이 같은가(병합 재현성)
  T3 제안 수정(trainable_token_indices 에 lm_head 도 넣기 + 출력 행 초기화): T1·T2 가 해결되는가, 병합 후 새 행 = 학습 값인가
결과: results/teacher7b_prep_20261125/check_untied_sft_cpu.json. 기존 파일은 고치지 않는다(제안 수정은 이 파일 안 함수로만).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/teacher7b/check_untied_sft_cpu.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vla_teacher"))
REPO = HERE.parents[1]


def tiny(tie, seed=0):
    import torch
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    import sft_common as S
    cfg = Qwen2VLConfig.from_pretrained(S.BASE_QWEN)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 2
    cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
    cfg.rope_scaling = {"type": "mrope", "rope_type": "default", "mrope_section": [2, 3, 3]}
    vc = cfg.vision_config
    vc.depth, vc.embed_dim, vc.num_heads, vc.hidden_size, vc.mlp_ratio = 1, 32, 2, 64, 2
    cfg.tie_word_embeddings = tie
    torch.manual_seed(seed)
    m = Qwen2VLForConditionalGeneration(cfg).float()
    m.config._attn_implementation = "sdpa"
    if tie:
        m.tie_weights()
    return m


def build_peft_untied(model, new_ids, r=16, alpha=32, dropout=0.05, targets="attn_mlp"):
    """제안: sft_common.build_peft 와 같되 묶이지 않은 lm_head 의 새 행도 학습 토큰으로 넣는다."""
    from peft import LoraConfig, get_peft_model
    import sft_common as S
    tti = {"embed_tokens": list(new_ids)}
    if not getattr(model.config, "tie_word_embeddings", False):
        tti["lm_head"] = list(new_ids)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", target_modules=S.lora_target_regex(targets),
                     trainable_token_indices=tti)
    pm = get_peft_model(model, cfg)
    for n, p in pm.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return pm


def init_out_rows(model, new_ids, n_base, seed=0):
    """제안: 묶이지 않은 lm_head 새 행 = 기존 출력 행 평균 + 씨드 고정 소잡음(입력 쪽 init_new_rows 'mean' 과 같은 규칙)."""
    import torch
    W = model.get_output_embeddings().weight
    with torch.no_grad():
        base = W[:n_base].float()
        mu, sd = base.mean(0), base.std(0)
        g = torch.Generator().manual_seed(seed + 1)
        noise = torch.randn(len(new_ids), W.shape[1], generator=g) * (0.1 * sd)
        for j, i in enumerate(new_ids):
            W[i] = (mu + noise[j]).to(W.dtype)


def run_case(tie, proposed):
    import torch
    import sft_common as S
    tok = S.make_processor(S.BASE_QWEN).tokenizer
    toks = [f"<t7b_{i}>" for i in range(300)]   # 행 수가 늘어나도록(2B: 151936 행 > 151657+300 → 이 시험은 n_tok 을 강제로 키움)
    out = {}
    m = tiny(tie)
    new_ids, n0 = S.add_special_tokens(tok, toks)
    S.resize_for_tokens(m, len(tok) + 1000)       # 실제 2,093 토큰 추가처럼 원래 행 수를 넘겨 resize 경로를 탄다
    S.init_new_rows(m, tok, toks, new_ids, n0, mode="desc", seed=0)
    if proposed and not tie:
        init_out_rows(m, new_ids, n0)
    head0 = m.get_output_embeddings().weight[new_ids].detach().clone()
    pm = (build_peft_untied if proposed else S.build_peft)(m, new_ids)
    names = [n for n, p in pm.named_parameters() if p.requires_grad and "trainable_tokens" in n]
    out["trainable_token_params"] = names
    # 한 step: 새 토큰을 정답으로 하는 CE → lm_head 새 행이 바뀌는가
    opt = torch.optim.SGD([p for p in pm.parameters() if p.requires_grad], lr=1.0)
    ids = torch.tensor([[1, 2, 3, new_ids[0], new_ids[1]]])
    o = pm(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
    o.loss.backward()
    opt.step()
    from peft import get_peft_model_state_dict
    sd = get_peft_model_state_dict(pm)   # 저장되는 어댑터(save_pretrained 와 같은 함수) — 병합 전에 뽑는다
    out["adapter_keys_tokens"] = [k for k in sd if "trainable_tokens" in k]
    merged = pm.merge_and_unload()
    head1 = merged.get_output_embeddings().weight[new_ids].detach()
    emb1 = merged.get_input_embeddings().weight[new_ids].detach()
    out["lm_head_new_rows_changed_by_training"] = bool((head1 - head0).abs().max() > 0)
    out["tied_after_merge"] = merged.get_output_embeddings().weight.data_ptr() == merged.get_input_embeddings().weight.data_ptr()
    # 병합 재현성: merge_teacher_lora.py 처럼 새 base 를 다시 만들고 resize → 어댑터 값을 얹었을 때 lm_head 새 행이 학습 결과와 같은가
    m2 = tiny(tie)
    tok2 = S.make_processor(S.BASE_QWEN).tokenizer
    S.add_special_tokens(tok2, toks)
    S.resize_for_tokens(m2, len(tok2) + 1000)
    out["adapter_has_lm_head_rows"] = any("lm_head" in k for k in sd)
    h2 = m2.get_output_embeddings().weight[new_ids].detach()
    out["remerge_lm_head_rows_equal_without_adapter"] = bool(torch.equal(h2, head1))
    out["emb_rows_finite"] = bool(torch.isfinite(emb1).all())
    return out


def main():
    import torch
    torch.set_num_threads(4)
    rep = {}
    for tie in (True, False):
        for proposed in (False, True):
            k = f"tie={tie} {'제안' if proposed else '현재'}"
            try:
                rep[k] = run_case(tie, proposed)
            except Exception as e:
                rep[k] = dict(error=f"{type(e).__name__}: {e}"[:500])
            print(k, json.dumps(rep[k], ensure_ascii=False)[:600], flush=True)
    p = REPO / "results/teacher7b_prep_20261125/check_untied_sft_cpu.json"
    json.dump(rep, open(p, "w"), ensure_ascii=False, indent=1)
    print("[ok]", p)


if __name__ == "__main__":
    main()
