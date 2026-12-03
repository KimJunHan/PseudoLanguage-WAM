# 수정(2026-12-03): 추론 경량화 A — 새 파일. 교사 v4H 캐시 선택 A(접두 18 층 순전파 1 회: context + reghead, 답 생성 없음)용 학생 로더.
#   원본 LoadTeacherCacheNusc(loading.py)는 무수정. 이 클래스는 그것을 상속해 (1) 읽는 폴더를 context 하나로 고정하고
#   (2) 색인 검사 규칙만 선택 A 값으로 바꾼다: 표본마다 색인 줄 존재 ∧ layout_ok=True ∧ constrained_decoding="none_prefix_only_A"
#   ∧ cache_option="inference_light_A" ∧ context_len = context/_meta.json 의 L. 위반은 예외(건너뛰지 않음). 텐서 형식·길이·유한성 검사는 원본 그대로.
#   출력 키(qwen_hidden·qwen_mask·qwen_type)와 유형 번호(context = 0)는 원본과 같다 → 디코더(QwenTokenAttn) 무수정.
import glob
import json
import os

from mmdet.datasets.builder import PIPELINES

from .loading import LoadTeacherCacheNusc

CONSTRAINT_A = "none_prefix_only_A"
OPTION_A = "inference_light_A"


@PIPELINES.register_module()
class LoadTeacherCacheNuscLightA(LoadTeacherCacheNusc):
    def __init__(self, cache_root, folders=("context",), hidden_dim=1536, expect_lens=None, meta_expect=None, check_finite=True):
        if list(folders) != ["context"]:
            raise ValueError(f"LoadTeacherCacheNuscLightA: 추론 경량화 A 는 context 폴더만 읽는다 (받은 값 {folders})")
        super().__init__(cache_root, folders=["context"], hidden_dim=hidden_dim, expect_lens=expect_lens, meta_expect=meta_expect,
                         check_finite=check_finite, require_index=False)   # 원본 색인 규칙(answer_grammar_v1)은 끄고 아래 규칙으로 검사
        files = sorted(glob.glob(os.path.join(cache_root, "_index", "teacher_*.jsonl")))
        if not files:
            raise FileNotFoundError(f"LoadTeacherCacheNuscLightA: 색인 {cache_root}/_index/teacher_*.jsonl 이 없다")
        self.index_a = {}
        for fp in files:
            with open(fp) as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    e = json.loads(ln)
                    t = e["token"]
                    if t in self.index_a and self.index_a[t]["teacher"] != e.get("teacher"):
                        raise ValueError(f"LoadTeacherCacheNuscLightA: {t} 가 두 교사 색인에 있다({fp})")
                    self.index_a[t] = dict(teacher=e.get("teacher"), layout_ok=e.get("layout_ok"), cd=e.get("constrained_decoding"),
                                           opt=e.get("cache_option"), L=e.get("context_len"))

    def __call__(self, input_dict):
        tok = input_dict.get("token")
        e = self.index_a.get(tok)
        if e is None:
            raise RuntimeError(f"교사 캐시 색인에 {tok} 가 없다(추출 미완료 표본) — {self.cache_root}/_index")
        if e["layout_ok"] is not True or e["cd"] != CONSTRAINT_A or e["opt"] != OPTION_A:
            raise ValueError(f"교사 캐시 {tok}: 색인 layout_ok={e['layout_ok']} constrained_decoding={e['cd']!r} cache_option={e['opt']!r} "
                             f"(기대 True / {CONSTRAINT_A!r} / {OPTION_A!r})")
        exp = self.expect_lens.get("context")
        if exp is not None and e["L"] is not None and int(e["L"]) != int(exp):
            raise ValueError(f"교사 캐시 {tok}: 색인 context_len={e['L']} != _meta L {exp}")
        return super().__call__(input_dict)


# 수정(2026-12-03): reghead 은닉 C1 입력 — context(3,999) 뒤에 reghead 쿼리 특징 300 × 256 을 붙인다(디코더 QwenTokenAttnRH 규약).
#   reghead/<token>.pt 의 hidden (300, 256) bf16·attn_mask (300,) uint8 를 검사(형식·유한성)하고 1536 폭으로 0 채워 qwen_hidden 뒤에,
#   attn_mask 를 qwen_mask 뒤에, 유형 7 을 qwen_type 뒤에 붙인다. 위반은 예외.
RH_TYPE = 7


@PIPELINES.register_module()
class LoadTeacherCacheNuscLightARH(LoadTeacherCacheNuscLightA):
    def __init__(self, *args, rh_len=300, rh_dim=256, **kwargs):
        super().__init__(*args, **kwargs)
        self.rh_len, self.rh_dim = int(rh_len), int(rh_dim)
        mp = os.path.join(self.cache_root, "reghead", "_meta.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"LoadTeacherCacheNuscLightARH: {mp} 없음")
        m = json.load(open(mp))
        if m.get("cache_option") != OPTION_A or int(m.get("L")) != self.rh_len or int(m.get("hidden_dim")) != self.rh_dim:
            raise ValueError(f"LoadTeacherCacheNuscLightARH: reghead _meta 불일치 {m.get('cache_option')} L={m.get('L')} D={m.get('hidden_dim')}")

    def __call__(self, input_dict):
        import torch
        from mmcv.parallel import DataContainer as DC
        out = super().__call__(input_dict)
        tok = out["token"]
        p = os.path.join(self.cache_root, "reghead", f"{tok}.pt")
        if not os.path.exists(p):
            raise FileNotFoundError(f"교사 캐시 누락: {p}")
        d = torch.load(p, map_location="cpu")
        h, m = d.get("hidden"), d.get("attn_mask")
        if not (torch.is_tensor(h) and tuple(h.shape) == (self.rh_len, self.rh_dim) and h.dtype == torch.bfloat16):
            raise ValueError(f"reghead hidden 형식 오류 {p}: {getattr(h, 'shape', None)} {getattr(h, 'dtype', None)}")
        if not (torch.is_tensor(m) and tuple(m.shape) == (self.rh_len,) and m.dtype == torch.uint8) or bool((m > 1).any()):
            raise ValueError(f"reghead attn_mask 형식 오류 {p}")
        if self.check_finite and not bool(torch.isfinite(h).all()):
            raise ValueError(f"reghead hidden 비유한 {p}")
        hp = torch.zeros(self.rh_len, self.hidden_dim, dtype=torch.bfloat16); hp[:, :self.rh_dim] = h
        qh, qm, qt = out["qwen_hidden"].data, out["qwen_mask"].data, out["qwen_type"].data
        out["qwen_hidden"] = DC(torch.cat([qh, hp[None]], 1), stack=True, pad_dims=None)
        out["qwen_mask"] = DC(torch.cat([qm, m[None]], 1), stack=True, pad_dims=None)
        out["qwen_type"] = DC(torch.cat([qt, torch.full((1, self.rh_len), RH_TYPE, dtype=qt.dtype)], 1), stack=True, pad_dims=None)
        return out
