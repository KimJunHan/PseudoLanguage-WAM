# 수정(2026-11-10): 사용자 결정 "인지 고정" — 2단계·MCMC SFT 에서 인지 가중치를 1단계 값에 고정하는 훅(새 파일).
#
# [무엇을] 학습 대상 정규식(trainable_regex + 디코더 operation_order 로 푼 trainable_ops)에 걸리지 않는 모든 파라미터를
#   requires_grad=False 로 둔다(백본·넥·깊이 가지·검출/지도 전용 모듈·디코더 det/map 과제별 FFN·norm·det/map 전용 gnn·
#   fc_before/fc_after·언어 융합의 det/map 게이트 qwen_token_attn.gate). 동결 모듈 안의 BN 은 매 micro-iter 시작에 eval 로 둬서
#   running_mean/var 가 바뀌지 않게 한다(IterBasedRunner 는 iter 마다 model.train() 을 부르므로 before_train_iter 에서 다시 건다).
# [옵티마이저] 옵티마이저는 이 훅보다 먼저 만들어져 동결 파라미터도 그룹에 들어 있다. 기울기가 None 이므로 AdamW 는 갱신·weight decay 를
#   모두 건너뛰고(torch: p.grad is None → continue), mmcv clip_grads·GradScaler.unscale_ 도 기울기 None 파라미터를 뺀다.
#   그래서 옵티마이저·lr 일정·재개 형식은 종전과 같다(동결 파라미터는 Adam 상태가 생기지 않는다 — 아래 검사).
#   단일 GPU(MMDataParallel)라 DDP find_unused_parameters 와 무관하다(분산이면 멈춘다 — 검증하지 않은 경로).
# [검증] (1) before_run: 동결/학습 파라미터 수를 기록하고, 동결 키 전부가 기준 체크포인트(ref_checkpoint = 1단계 EMA)와 비트 동일한지
#   확인(load_from·재개 직후). (2) 체크포인트 저장 직후(다음 iter 시작)와 학습 끝(after_run): 동결 텐서(파라미터 + 동결 BN 버퍼)가 기준과
#   비트 동일, 기울기 None, 옵티마이저 상태 없음, EMASidecarHook 의 EMA 텐서도 기준과 비트 동일. 하나라도 어긋나면 RuntimeError(멈춤).
# [EMA] EMASidecarHook 은 이 훅의 frozen_state_keys 를 읽어 그 키는 평균하지 않는다(상수의 EMA 도 반올림으로 1 ulp 씩 달라질 수 있어
#   "최종 인지 = 1단계" 가 비트 단위로 깨지기 때문). 그래서 이 훅의 priority 는 EMA 훅보다 앞(VERY_HIGH)이어야 한다 — EMA 훅이 단언한다.
import re

import torch
from mmcv.parallel import is_module_wrapper
from mmcv.runner import HOOKS, CheckpointHook, Hook, get_dist_info
from torch.nn.modules.batchnorm import _BatchNorm


def build_trainable_regex(trainable_regex, operation_order=None, trainable_ops=None):
    """학습 대상 정규식 한 개를 만든다. trainable_ops = {연산 이름: None(그 층 전체) | [attns 번호, ...]} 를
    operation_order 의 층 번호로 풀어 'head.onedecoder_head.layers.<i>.' 또는 '...layers.<i>.attns.<j>.' 접두로 더한다.
    check_frozen_ckpt.py 도 같은 함수를 쓴다(학습·검사 기준 일치)."""
    pats = [trainable_regex] if isinstance(trainable_regex, str) else list(trainable_regex)
    for op, sub in (trainable_ops or {}).items():
        idx = [i for i, o in enumerate(operation_order or []) if o == op]
        if not idx:
            raise ValueError(f"trainable_ops: operation_order 에 '{op}' 가 없다")
        for i in idx:
            if sub is None:
                pats.append(rf"^head\.onedecoder_head\.layers\.{i}\.")
            else:
                pats.extend(rf"^head\.onedecoder_head\.layers\.{i}\.attns\.{int(j)}\." for j in sub)
    return re.compile("|".join(f"(?:{p})" for p in pats))


@HOOKS.register_module()
class FreezeParamsHook(Hook):
    def __init__(self, trainable_regex, trainable_ops=None, ref_checkpoint=None,
                 expect_frozen_prefixes=(), expect_trainable_prefixes=(), frozen_alias_prefixes=()):
        self.trainable_regex = trainable_regex
        self.trainable_ops = trainable_ops
        self.ref_checkpoint = ref_checkpoint
        self.expect_frozen_prefixes = tuple(expect_frozen_prefixes)
        self.expect_trainable_prefixes = tuple(expect_trainable_prefixes)
        # 공유 모듈의 두 번째 이름(예: ego_anchor_encoder = det_anchor_encoder 같은 객체). named_parameters 는 첫 이름만 내므로
        #   동결 여부는 첫 이름이 정하고, state_dict 의 다른 이름도 동결 키로 다뤄야 한다(EMA 평균 제외·검사). 학습 정규식에 걸리는
        #   별칭은 여기 접두로 명시해야 한다 — before_run 이 실제 별칭과 같은지 단언(check_frozen_ckpt.py 도 이 목록을 쓴다).
        self.frozen_alias_prefixes = tuple(frozen_alias_prefixes)
        self.frozen_state_keys = None  # EMASidecarHook 이 읽는다(before_run 뒤에 채워짐)

    def _model(self, runner):
        m = runner.model
        return m.module if is_module_wrapper(m) else m

    def before_run(self, runner):
        _, world = get_dist_info()
        if world > 1:
            raise RuntimeError("FreezeParamsHook: 단일 GPU 전용(분산 학습 경로는 검증하지 않음)")
        model = self._model(runner)
        dec = model.head.onedecoder_head
        self.rx = build_trainable_regex(self.trainable_regex, list(dec.operation_order), self.trainable_ops)
        named = dict(model.named_parameters())
        self.frozen_names = [n for n in named if not self.rx.search(n)]
        train_names = [n for n in named if self.rx.search(n)]
        for n in self.frozen_names:
            named[n].requires_grad_(False)
        fz = set(self.frozen_names)
        # 동결 BN: 파라미터가 모두 동결인 _BatchNorm (학습 대상 모듈 안의 BN — ego/plan feature_encoder — 은 종전대로 train)
        self.frozen_bn = []
        bn_buf_keys = []
        for mn, mod in model.named_modules():
            if isinstance(mod, _BatchNorm):
                ps = [f"{mn}.{pn}" for pn, _ in mod.named_parameters()]
                if ps and all(p in fz for p in ps):
                    self.frozen_bn.append(mod)
                    bn_buf_keys += [f"{mn}.{bn}" for bn, _ in mod.named_buffers()]
        # 동결 상태 키 = 동결 파라미터·동결 BN 버퍼와 같은 텐서 객체를 가리키는 state_dict 키 전부(공유 모듈 별칭 포함)
        sdv = model.state_dict(keep_vars=True)
        fz_ids = {id(named[n]) for n in self.frozen_names} | {id(sdv[k]) for k in bn_buf_keys}
        self.frozen_state_keys = [k for k, v in sdv.items() if id(v) in fz_ids]
        alias = sorted(k for k in self.frozen_state_keys if self.rx.search(k))
        want = sorted(k for k in sdv if k.startswith(self.frozen_alias_prefixes)) if self.frozen_alias_prefixes else []
        if alias != want:
            raise RuntimeError(f"FreezeParamsHook: 학습 정규식에 걸리지만 동결 텐서를 가리키는 별칭 키 {alias[:10]}(총 {len(alias)}) 가 "
                               f"frozen_alias_prefixes {self.frozen_alias_prefixes} 의 키(총 {len(want)})와 다르다")
        if alias:
            runner.logger.info(f"[Freeze] 공유 모듈 별칭 키 {len(alias)} 개도 동결(접두 {self.frozen_alias_prefixes})")
        missing = [p for p in self.expect_frozen_prefixes if not any(n.startswith(p) for n in self.frozen_names)]
        leaked = [n for n in train_names if n.startswith(self.expect_frozen_prefixes)] if self.expect_frozen_prefixes else []
        miss_t = [p for p in self.expect_trainable_prefixes if not any(n.startswith(p) for n in train_names)]
        if missing or leaked or miss_t:
            raise RuntimeError(f"FreezeParamsHook: 동결 집합 검사 실패 — 동결 기대 접두 중 빈 것 {missing}, 동결 접두인데 학습 대상 "
                               f"{leaked[:10]}, 학습 기대 접두 중 빈 것 {miss_t}")
        nf = sum(named[n].numel() for n in self.frozen_names)
        nt = sum(named[n].numel() for n in train_names if named[n].requires_grad)
        runner.logger.info(f"[Freeze] 동결 파라미터 {len(self.frozen_names)} 텐서 / {nf:,} 개, 학습 파라미터 "
                           f"{sum(named[n].requires_grad for n in train_names)} 텐서 / {nt:,} 개, 동결 BN {len(self.frozen_bn)} 개 "
                           f"(동결 상태 키 {len(self.frozen_state_keys)})")
        groups = {}
        for n in self.frozen_names:
            g = re.sub(r"\.\d+\.", ".N.", n).split(".")
            g = ".".join(g[:2] if g[0] != "head" else g[:4] if g[2] == "layers" else g[:3])
            groups[g] = groups.get(g, 0) + named[n].numel()
        runner.logger.info("[Freeze] 동결 접두별 파라미터 수: " + ", ".join(f"{k}={v:,}" for k, v in sorted(groups.items())))
        # 기준 체크포인트(1단계 EMA)
        self.ref = None
        if self.ref_checkpoint:
            st = torch.load(self.ref_checkpoint, map_location="cpu")
            st = st.get("state_dict", st)
            bad = [k for k in self.frozen_state_keys if k not in st or st[k].shape != model.state_dict()[k].shape]
            if bad:
                raise RuntimeError(f"FreezeParamsHook: 기준 {self.ref_checkpoint} 에 없거나 모양이 다른 동결 키 {len(bad)} 개 {bad[:10]}")
            self.ref = {k: st[k].clone() for k in self.frozen_state_keys}
            del st
        self.ckpt_hook = ([h for h in runner.hooks if isinstance(h, CheckpointHook)] or [None])[0]
        self._check(runner, "before_run(load_from/재개 직후)")

    def before_train_iter(self, runner):
        for m in self.frozen_bn:
            m.eval()
        h = self.ckpt_hook
        if h is not None and runner.iter > 0 and runner.iter % h.interval == 0:
            self._check(runner, f"체크포인트 iter_{runner.iter} 직후")

    def after_run(self, runner):
        self._check(runner, f"학습 끝(iter {runner.iter})")

    @torch.no_grad()
    def _check(self, runner, when):
        model = self._model(runner)
        named = dict(model.named_parameters())
        sd = model.state_dict()
        errs = []
        for n in self.frozen_names:
            p = named[n]
            if p.requires_grad or p.grad is not None:
                errs.append(f"{n}: requires_grad={p.requires_grad}, grad={'있음' if p.grad is not None else 'None'}")
            if p in runner.optimizer.state and len(runner.optimizer.state[p]):
                errs.append(f"{n}: 옵티마이저 상태가 있다")
        if self.ref is not None:
            for k in self.frozen_state_keys:
                v = sd[k].detach().cpu()
                if v.dtype != self.ref[k].dtype or not torch.equal(v, self.ref[k]):
                    errs.append(f"{k}: 기준과 다르다(최대차 {(v.double() - self.ref[k].double()).abs().max().item():.3e})")
            ema = [h for h in runner.hooks if type(h).__name__ == "EMASidecarHook" and getattr(h, "active", False)]
            for h in ema:
                for k, e in zip(h.keys, h.ema):
                    if k in self.ref and not torch.equal(e.detach().cpu(), self.ref[k].float()):
                        errs.append(f"EMA {k}: 기준과 다르다")
        if errs:
            raise RuntimeError(f"[Freeze] {when}: 동결 검사 실패 {len(errs)} 건: {errs[:20]}")
        runner.logger.info(f"[Freeze] {when}: 동결 텐서 {len(self.frozen_state_keys)} 개 기준과 비트 동일·기울기 없음·옵티마이저 상태 없음"
                           + ("" if self.ref is not None else " (기준 체크포인트 없음 — 값 비교 생략)"))
