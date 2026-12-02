# 수정(2026-12-01): 교사 재생성 v3 — Q1(main)·Q2(far) 정답의 문법 제약 생성 표. v2 answer_grammar.py 의 규칙을 그대로
#   일반화(고정 길이 N_POS 를 인자로, 칸 묶음 여러 개). v2 파일은 수정하지 않는다.
"""위치별 문법 집합 + 강제 채움 + 빈 칸 전파 + '-00.0' 금지 (v2 AnswerGrammar 와 같은 상태 규칙).

빈 칸 전파: Q1 은 Objects 8 칸 → More K−8 칸을 한 줄로 본다(Objects 에 빈 칸이 있으면 More 도 전부 빈 칸 — 순위 9.. 는
후보가 8 개 넘을 때만 있다). Q2 는 Far M 칸.
기본 집합(base): build_base(train GT 정답) = 위치별 TRAIN 토큰 합집합 + 숫자 자리 0–9 + 행동 자리 전체(v2 와 같은 규칙).
  base='grammar' 면 문법 집합 전체(+<_>) — 모델 없는 무작위 보행 검사용.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import common_v3 as C3  # noqa: E402
import common_v2 as V  # noqa: E402

FILL, END = "<_>", "<|im_end|>"
CONSTRAINT_NAME = {"main": "answer_grammar_v3_main", "far": "answer_grammar_v3_far"}


def _one(tok, s):
    ids = tok(s, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise RuntimeError(f"{s!r} 가 토큰 1 개가 아니다: {ids}")
    return int(ids[0])


def grammar_table(tok, qtype, k_total=C3.K_TOTAL_DEFAULT, m_far=C3.M_FAR_DEFAULT):
    one = lambda s: _one(tok, s)  # noqa: E731
    I = dict(fill=one(FILL), none=one("<none>"), na=one("<na>"), end=one(END), plus=one("+"), minus=one("-"),
             dot=one("."), zero=one("0"), static=one("<static>"), pc=one("<pc>"), pc_on=one("<pc_on>"),
             pc_none=one("<pc_none>"), div=one("<div>"), bnd=one("<bnd>"), free=one("<free>"))
    D = frozenset(one(d) for d in "0123456789")
    CLS = frozenset(one(t) for t in V.CLS_TOK.values()); SEC = frozenset(one(t) for t in V.SEC_TOK.values())
    HEAD = frozenset(one(t) for t in V.HEAD_TOK.values()); TTC = frozenset(one(t) for t in V.TTC_TOK.values())
    LON = frozenset(one(t) for t in V.LON_TOK.values()); LAT = frozenset(one(t) for t in V.LAT_TOK.values())
    ACT = frozenset(one(f"<action_{k}>") for k in range(V.ACTION_K))
    SIGN = frozenset((I["plus"], I["minus"]))
    cls, heads, header, slot_heads, sn_last, groups = [], [], [], [], {}, {}

    def put(c, h=None):
        cls.append(frozenset(c)); heads.append(dict(h or {}))

    def lit(text, name):
        a = len(cls)
        for i in tok(text, add_special_tokens=False)["input_ids"]:
            header.append(len(cls)); put({int(i)})
        groups["hdr_" + name] = (a, len(cls))

    def sn(h=None):
        s0 = len(cls); put(SIGN | set(h or {}), h); put(D); put(D); put({I["dot"]}); put(D); sn_last[len(cls) - 1] = s0

    def un(h=None):
        put(D | set(h or {}), h); put(D); put({I["dot"]}); put(D)

    def slot57():
        slot_heads.append(len(cls))
        put(CLS | {I["none"]}, {I["none"]: C3.SLOT - 1})
        put(SEC); sn(); sn(); un(); un(); put(HEAD | {I["na"]})
        put(SEC | {I["static"], I["na"]}, {I["na"]: 4}); put(D); put(D); put({I["dot"]}); put(D)
        for _ in range(3):
            sn({I["na"]: 9}); sn()
        put(TTC | {I["na"]})

    def slot26():
        slot_heads.append(len(cls))
        put(CLS | {I["none"]}, {I["none"]: C3.FAR_SLOT - 1})
        put(SEC); sn(); sn(); un(); un(); put(HEAD | {I["na"]})
        put(SEC | {I["static"], I["na"]}, {I["na"]: 4}); put(D); put(D); put({I["dot"]}); put(D)

    if qtype == "main":
        lit("Objects: ", "objects")
        a = len(cls)
        for _ in range(C3.N_V2_SLOTS):
            slot57()
        groups["objects"] = (a, len(cls))
        lit(C3.HDR_MORE, "more")
        a = len(cls)
        for _ in range(k_total - C3.N_V2_SLOTS):
            slot57()
        groups["more"] = (a, len(cls))
        lit("\nMap: ", "map")
        a = len(cls)
        put({I["na"], I["pc"], I["pc_on"], I["pc_none"]}, {I["na"]: V.MAP_LINE_FIELDS - 1, I["pc_on"]: 5, I["pc_none"]: 5})
        put(SEC); un(); put({I["div"]}); put(D); put(D); put({I["bnd"]}); put(D); put(D)
        for y in V.LANE_Y:
            put({one(V.AT_TOK[y])})
            for _k in range(4):
                un({I["none"]: 3})
        put({I["free"]}); un()
        groups["map"] = (a, len(cls))
        lit("\nIntent: ", "intent")
        a = len(cls); put(LON | {I["na"]}, {I["na"]: 1}); put(LAT); groups["intent"] = (a, len(cls))
        lit("\nAction: ", "action")
        a = len(cls); put(ACT | {I["na"]}, {I["na"]: 5})
        for _k in range(5):
            put(ACT)
        groups["action"] = (a, len(cls))
    elif qtype == "far":
        lit(C3.HDR_FAR, "far")
        a = len(cls)
        for _ in range(m_far):
            slot26()
        groups["far"] = (a, len(cls))
    else:
        raise ValueError(qtype)
    n_answer = len(cls)
    put({I["end"]})
    return dict(cls=cls, heads=heads, header=header, slot_heads=slot_heads, sn_last=sn_last, ids=I, digits=D, act=ACT,
                n_answer=n_answer, n_pos=n_answer + 1, groups=groups, qtype=qtype)


def build_base(tok, T, answers=None):
    """answers=None → 문법 집합 전체(+<_>, 무작위 보행 검사용). 아니면 TRAIN 정답 합집합(+숫자·행동 자리 전체)."""
    n = T["n_answer"]
    if answers is None:
        base = [set(c) | {T["ids"]["fill"]} for c in T["cls"][:n]]
    else:
        base = [set() for _ in range(n)]
        for s in answers:
            ids = tok(s, add_special_tokens=False)["input_ids"]
            if len(ids) != n:
                raise RuntimeError(f"정답 토큰 {len(ids)} != {n}")
            for t, i in enumerate(ids):
                base[t].add(int(i))
        for t in range(n):
            if base[t] & T["digits"]:
                base[t] |= set(T["digits"])
            if base[t] & T["act"]:
                base[t] |= set(T["act"])
    base.append({T["ids"]["end"]})
    return base


class _St:
    __slots__ = ("t", "force_until", "empty", "hist")

    def __init__(self):
        self.t, self.force_until, self.empty, self.hist = 0, 0, False, []


class GrammarV3:
    """v2 AnswerGrammar 와 같은 키·규칙, 길이만 인자."""

    def __init__(self, T, base):
        self.T, self.n_pos = T, T["n_pos"]
        I = T["ids"]
        self.fill, self.none, self.end, self.zero, self.minus, self.dot = I["fill"], I["none"], I["end"], I["zero"], I["minus"], I["dot"]
        self.slot_heads, self.sn_last, self.heads = set(T["slot_heads"]), dict(T["sn_last"]), T["heads"]
        self.base = [frozenset(b) for b in base]
        if len(self.base) != self.n_pos:
            raise RuntimeError("base 길이 불일치")
        self.allow = []
        for t in range(self.n_pos):
            extra = self.base[t] - T["cls"][t] - {self.fill}
            if extra:
                raise RuntimeError(f"위치 {t}: 기본 집합 토큰이 문법 밖")
            self.allow.append(sorted(self.base[t] & T["cls"][t]))
        self.allow_nz = {t: [i for i in self.allow[t] if i != self.zero] for t in self.sn_last}
        forced = {t for t in range(self.n_pos) if self.base[t] == {self.fill}}
        for t in range(self.n_pos):
            if not self.allow[t] and t not in forced:
                raise RuntimeError(f"위치 {t}: 허용 집합이 비었다")
            for i, n in self.heads[t].items():
                if i in self.allow[t] and any(self.fill not in self.base[u] for u in range(t + 1, t + 1 + n)):
                    raise RuntimeError(f"위치 {t}: 강제 채움 위치에 <_> 없음")
        sh = sorted(self.slot_heads)
        for a, b in zip(sh, sh[1:]):
            if self.none in self.allow[a] and self.none not in self.allow[b]:
                raise RuntimeError(f"칸 머리 {a} <none> 허용, {b} 불허")

    def start(self):
        return _St()

    def key(self, st):
        t = st.t
        if t >= self.n_pos:
            raise IndexError(t)
        if t < st.force_until:
            return ("F",)
        if st.empty and t in self.slot_heads:
            return ("N",)
        if t in self.sn_last and st.hist[-4:] == [self.minus, self.zero, self.zero, self.dot]:
            return ("Z", t)
        return ("B", t)

    def allowed_list(self, k):
        if k[0] == "F":
            return [self.fill]
        if k[0] == "N":
            return [self.none]
        lst = self.allow_nz[k[1]] if k[0] == "Z" else self.allow[k[1]]
        if not lst:
            raise RuntimeError(f"허용 집합이 비었다: {k}")
        return lst

    def step(self, st, i):
        i = int(i); k = self.key(st)
        if i not in self.allowed_list(k):
            raise ValueError(f"위치 {st.t}: 토큰 {i} 불허({k})")
        t = st.t
        if k[0] != "F":
            n = self.heads[t].get(i)
            if n:
                st.force_until = t + 1 + n
            if t in self.slot_heads and i == self.none:
                st.empty = True
        st.hist.append(i); st.t += 1

    def accepts(self, ids):
        st = self.start()
        for t, i in enumerate(ids):
            try:
                self.step(st, i)
            except (ValueError, IndexError):
                return False, t
        return True, -1

    def random_walk(self, n, seed=0):
        import random
        rng = random.Random(seed)
        out = []
        for _ in range(n):
            st, ids = self.start(), []
            for _t in range(self.n_pos):
                i = rng.choice(self.allowed_list(self.key(st)))
                self.step(st, i); ids.append(i)
            out.append(ids)
        return out

    def mask_scores(self, scores, keys):
        """HF LogitsProcessor 용(v2 와 같은 방식)."""
        import torch
        out = torch.full_like(scores, float("-inf"))
        for b, k in enumerate(keys):
            idx = torch.tensor(self.allowed_list(k), dtype=torch.long, device=scores.device)
            out[b, idx] = scores[b, idx]
        return out


def make_logits_processor(grammar, prompt_len, batch):
    from transformers import LogitsProcessor

    class _P(LogitsProcessor):
        def __init__(self):
            self.states = [grammar.start() for _ in range(batch)]
            self.t = 0

        def __call__(self, input_ids, scores):
            t = int(input_ids.shape[1]) - prompt_len
            if t != self.t or input_ids.shape[0] != batch:
                raise RuntimeError(f"문법 제약기 위치 {t} != {self.t}")
            if t > 0:
                for b, st in enumerate(self.states):
                    grammar.step(st, input_ids[b, -1])
            self.t += 1
            return grammar.mask_scores(scores, [grammar.key(st) for st in self.states])

    return _P()
