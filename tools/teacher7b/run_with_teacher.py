# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 기존 교사 스크립트(train_sft*.py·merge_teacher_lora.py·eval_teacher.py·
#   extract_teacher_cache_*.py·train_qa_full.py)를 고치지 않고 교사 모델만 바꿔 실행하는 감싸개.
"""사용:
  PYTHONPATH=. python tools/teacher7b/run_with_teacher.py --teacher 7b -- tools/vla_teacher/train_sft.py --fold A --dry_run ...
  PYTHONPATH=. python tools/teacher7b/run_with_teacher.py --teacher 7b --check            # 패치 적용 확인만(CPU, 모델 적재 없음)

하는 일(프로세스 안 모듈 속성만 바꾼 뒤 runpy 로 대상 스크립트를 __main__ 으로 실행 — 대상 파일 바이트 불변):
  (1) sft_common.BASE_QWEN = 7B 경로. 대상 스크립트의 `from sft_common import BASE_QWEN` 은 실행 시점에 읽으므로 기본 --base 가 7B 가 되고,
      base_chain_info(원본 Qwen 출처 검사)·QA meta 검사도 7B 기준으로 돈다(2B base 와 섞이면 거부 — 기존 검사 그대로).
  (2) 7B 는 lm_head 를 묶지 않는다 → sft_common.build_peft 를 'trainable_token_indices 에 lm_head 도 포함' 판으로 바꾸고,
      init_new_rows 뒤 lm_head 새 행을 씨드 고정 규칙(기존 출력 행 평균 + 0.1σ 잡음)으로 초기화한다.
      근거: tools/teacher7b/check_untied_sft_cpu.py — 현재 코드로는 lm_head 새 행이 학습되지 않고 어댑터에도 저장되지 않음
      (results/teacher7b_prep_20261125/check_untied_sft_cpu.json). 2B(tie=True)에서는 두 함수 모두 종전과 같은 동작(분기 없음).
  (3) 병합(merge_teacher_lora.py): PeftModel.from_pretrained 가 어댑터 설정의 lm_head 토큰 어댑터를 함께 얹으므로 추가 패치 없음.
      단 resize 직후 lm_head 새 행은 어댑터 값으로 덮어써지는지 병합 뒤 검사가 필요(실제 7B 병합 때 check 단계 — 문서 §4).
--teacher 2b 이면 아무것도 바꾸지 않는다(2B 재현 경로 = 기존 명령과 동일).
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vla_teacher"))
from teacher_spec import TEACHERS  # noqa: E402

TAG = "# 수정(2026-11-25): 교사 7B 전환 준비"


def apply(teacher):
    import sft_common as S
    spec = TEACHERS[teacher]
    if teacher == "2b":
        return S
    S.BASE_QWEN = spec["path"]
    orig_build_peft = S.build_peft
    orig_init = S.init_new_rows

    def build_peft(model, new_ids, r=16, alpha=32, dropout=0.05, targets="attn_mlp"):
        if getattr(model.config, "tie_word_embeddings", False):
            return orig_build_peft(model, new_ids, r, alpha, dropout, targets)
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                         target_modules=S.lora_target_regex(targets),
                         trainable_token_indices={"embed_tokens": list(new_ids), "lm_head": list(new_ids)})
        pm = get_peft_model(model, cfg)
        for n, p in pm.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        return pm

    def init_new_rows(model, tok, toks, new_ids, n_base, mode="desc", seed=0):
        orig_init(model, tok, toks, new_ids, n_base, mode=mode, seed=seed)
        if getattr(model.config, "tie_word_embeddings", False):
            return
        import torch
        W = model.get_output_embeddings().weight
        with torch.no_grad():
            base = W[:n_base].float()
            mu, sd = base.mean(0), base.std(0)
            g = torch.Generator().manual_seed(seed + 1)
            noise = torch.randn(len(new_ids), W.shape[1], generator=g) * (0.1 * sd.cpu())
            for j, i in enumerate(new_ids):
                W[i] = (mu + noise[j].to(mu.device)).to(W.dtype)

    S.build_peft = build_peft
    S.init_new_rows = init_new_rows
    S._teacher7b_patched = dict(teacher=teacher, base=spec["path"])
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=list(TEACHERS), required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("script", nargs="?")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    S = apply(a.teacher)
    print(f"[teacher] {a.teacher}: BASE_QWEN={S.BASE_QWEN} patched={getattr(S, '_teacher7b_patched', None)}", flush=True)
    if a.check:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(S.BASE_QWEN)
        assert c.hidden_size == TEACHERS[a.teacher]["hidden"] and c.num_hidden_layers == TEACHERS[a.teacher]["layers"]
        assert c.tie_word_embeddings == TEACHERS[a.teacher]["tie_word_embeddings"]
        print(f"[check] config hidden {c.hidden_size} layers {c.num_hidden_layers} tie {c.tie_word_embeddings} OK", flush=True)
        return
    if not a.script:
        raise SystemExit("대상 스크립트 필요")
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    sys.argv = [a.script] + args
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.script)))
    runpy.run_path(a.script, run_name="__main__")


if __name__ == "__main__":
    main()
