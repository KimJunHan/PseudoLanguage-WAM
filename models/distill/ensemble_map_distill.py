# 수정(2026-11-30): 사용자 지시 "nuScenes 성능 개선 다른 방향을 GPU 2번에서" — 새 파일. 설계·근거·관문: docs/nusc_gpu2_direction_20261130.md.
#   언어 1단계 EMA 세 개(nuImages·ImageNet 초기값, 과업별·공유 FFN)의 지도 예측을 11-25 앙상블 규칙(tools/lang_distill_study/ensemble_fuse.py
#   fuse_map, 측정 전에 고정된 규칙)으로 합친 것을 정답으로, 2단계 학생의 지도 예측만 증류한다(검출 증류 없음 — 검출 증류는 앞선 두 갈래에서
#   AMOTA 를 낮췄다: 레이더 −.0064, 자기 증류 −.0033; docs/lang_distill_study_20261125.md §2.2).
#   - 부모 SoftMatchPerceptionDistillSparseDetector(models/distill/soft_match.py, 수정 없음): 정합 분류 비용 = 교사 확률 가중.
#   - 교사 적재·교사 입력은 LanguageSelfDistillSparseDetector(models/distill/self_distill.py, 수정 없음)와 같은 절차를 교사마다 쓴다
#     (언어 모델만 허용, strict 적재, eval·GridMask 끔·동결, 리스트에 담아 state_dict·EMA·optimizer 밖, 스트림 그룹별 시간 뱅크).
#   - 융합(교사 마지막 층 지도 100 질의 × 3): 클래스(argmax)마다 점수(max sigmoid) 내림차순 탐욕 묶음, 거리 = 점별 평균 거리
#     (정·역방향 중 작은 쪽) < 1.0 m, 묶음당 교사 하나; 융합 선 = 대표 방향에 맞춘 점별 점수 가중 평균, 융합 클래스 확률 벡터 = 구성 확률 합 / 3
#     (빠진 교사 0), 점수 = 융합 확률[묶음 클래스] = 구성 점수 합 / 3. 상위 K(map_topk) 개를 부모와 같은 정답 형식(38 순열·닫힌 선 판정)으로.
#     fuse_map 과 같은 규칙인지는 tools/ens_map_distill/test_cpu.py 가 numpy 원본과 비교해 확인한다.
#   - 손실·정합: 부모와 같은 식(지도 분류 연속 focal × w_map_cls, 선 LinesL1 × 교사 점수 × w_map_line)을 지도에만. w_det_* 는 0 이어야 한다.
#   추론·평가 config·체크포인트 키는 일반 언어 2단계와 같다(새 매개변수 0 개).
#   실패를 조용히 넘기지 않는다: 교사 누락·키 불일치·언어 키 누락·비유한 교사 출력·융합 결과가 K 개보다 적으면 멈춘다.
import numpy as np
import torch
from mmdet.models import DETECTORS

from .perception_distill import PerceptionDistillSparseDetector, _soft_focal
from .self_distill import LanguageSelfDistillSparseDetector, _LANG_KEYS
from .soft_match import SoftMatchPerceptionDistillSparseDetector
from ..common.sync_free import gather_to_host, lsa_many, to_device_async_many

__all__ = ["EnsembleMapDistillSparseDetector", "fuse_map_frame"]

MAP_THR = 1.0   # tools/lang_distill_study/ensemble_fuse.py MAP_THR 와 같음


def fuse_map_frame(probs, pts, keep):
    """한 프레임 융합. probs: [M 개 (Q, C)] 교사 클래스 확률, pts: [M 개 (Q, P, 2)] 선(m).
    반환: prob (keep, C), pts (keep, P, 2), score (keep,), label (keep,) — 점수 내림차순.
    규칙은 ensemble_fuse.fuse_map 과 같다(점수 = max 확률, 클래스 = argmax, 묶음 점수 = 합 / M). 확률 벡터는 구성 합 / M."""
    M = len(probs)
    Pr = np.concatenate(probs).astype(np.float64)
    V = np.concatenate(pts).astype(np.float64)
    S = Pr.max(1)
    L = Pr.argmax(1)
    mid = np.concatenate([np.full(len(p), m) for m, p in enumerate(probs)])
    ov, op, os_, ol = [], [], [], []
    for c in np.unique(L):
        sel = np.where(L == c)[0]
        sel = sel[np.argsort(-S[sel], kind="stable")]
        v = V[sel]
        used = np.zeros(len(sel), bool)
        for a in range(len(sel)):
            if used[a]:
                continue
            used[a] = True
            df = np.linalg.norm(v - v[a], axis=2).mean(1)
            dr = np.linalg.norm(v[:, ::-1] - v[a], axis=2).mean(1)
            d = np.minimum(df, dr)
            members, have = [a], {mid[sel[a]]}
            for j in np.where((~used) & (d < MAP_THR))[0]:
                if mid[sel[j]] in have:
                    continue
                have.add(mid[sel[j]]); members.append(j); used[j] = True
            p = np.stack([v[j] if df[j] <= dr[j] else v[j, ::-1] for j in members])
            w = S[sel[members]]
            ov.append((p * w[:, None, None]).sum(0) / w.sum())
            op.append(Pr[sel[members]].sum(0) / M)
            os_.append(w.sum() / M)
            ol.append(c)
    if len(os_) < keep:
        raise RuntimeError(f"지도 융합 묶음 {len(os_)} 개 < 상위 K {keep}")
    o = np.argsort(-np.asarray(os_), kind="stable")[:keep]
    return (np.stack(op)[o], np.stack(ov)[o], np.asarray(os_)[o], np.asarray(ol, np.int64)[o])


@DETECTORS.register_module()
class EnsembleMapDistillSparseDetector(SoftMatchPerceptionDistillSparseDetector):
    _build_teacher = staticmethod(LanguageSelfDistillSparseDetector._build_teacher)

    def __init__(self, distill_teachers, distill_loss, **kwargs):
        teachers = list(distill_teachers)
        if len(teachers) < 2:
            raise ValueError("앙상블 교사는 2 개 이상")
        PerceptionDistillSparseDetector.__init__(self, distill_teacher=teachers[0], distill_loss=distill_loss, **kwargs)
        with torch.random.fork_rng(devices=[]):    # 부모와 같이 교사 생성이 CPU 난수를 소비하지 않게
            for d in teachers[1:]:
                self._teacher.append(self._build_teacher(d))
        if self.d_w_det_cls != 0.0 or self.d_w_det_box != 0.0:
            raise ValueError("지도 전용 증류: w_det_cls·w_det_box 는 0 이어야 한다")
        self._teachers_ready = False

    # ------------------------------------------------------------------ 교사 순전파(교사마다 self_distill 과 같은 절차)
    def _teacher_forward(self, img, data):
        if not self._teachers_ready:
            for T in self._teacher:
                T.to(img.device)
                if getattr(self, "fp16_enabled", False):
                    for m in T.modules():
                        if hasattr(m, "fp16_enabled"):
                            m.fp16_enabled = True
            self._teachers_ready = True
        miss = [k for k in _LANG_KEYS if k not in data]
        if miss:
            raise KeyError(f"앙상블 교사 입력 {miss} 가 학습 데이터에 없다")
        cls_l, reg_l = [], []
        with torch.no_grad():
            for T in self._teacher:
                T.eval()
                tdata = dict(data)                    # 교사마다 얕은 사본(언어 키 포함)
                fm = T.extract_feat(img)
                tdata = T._maybe_extract_bev(tdata)
                tdata = T._maybe_load_qwen_cache(tdata)
                mp = T.head(img, fm, tdata)[1]
                cls_l.append(mp["classification"][-1].float())
                reg_l.append(mp["prediction"][-1].float())
        allv = cls_l + reg_l
        if not bool(torch.stack([torch.isfinite(v).all() for v in allv]).all()):
            raise FloatingPointError("앙상블 교사 지도 출력이 유한하지 않다")
        return dict(map_cls=cls_l, map_reg=reg_l)

    # ------------------------------------------------------------------ 융합 정답(부모 _pseudo_map 과 같은 형식)
    def _pseudo_map(self, t):
        probs = [c.sigmoid() for c in t["map_cls"]]
        B, Q, C = probs[0].shape
        dev = probs[0].device
        host_p = gather_to_host(probs)              # 동기화 1 회
        host_r = gather_to_host(t["map_reg"])
        K = self.d_map_topk
        P, L, S, Lab = [], [], [], []
        for b in range(B):
            p, v, s, lab = fuse_map_frame([hp[b] for hp in host_p], [hr[b].reshape(Q, -1, 2) for hr in host_r], K)
            P.append(p); L.append(v); S.append(s); Lab.append(lab)
        prob = torch.as_tensor(np.stack(P), dtype=torch.float32, device=dev)          # (B, K, C)
        pts = torch.as_tensor(np.stack(L), dtype=torch.float32, device=dev)           # (B, K, P, 2)
        score = torch.as_tensor(np.stack(S), dtype=torch.float32, device=dev)         # (B, K)
        labels = torch.as_tensor(np.stack(Lab), dtype=torch.long, device=dev)
        lines, closed = [], []
        for b in range(B):
            l, c = self._permute_lines(pts[b], labels[b])
            lines.append(l); closed.append(c)
        return dict(score=score, prob=prob, labels=[l for l in labels], lines=lines, closed=torch.stack(closed))

    # ------------------------------------------------------------------ 지도만 정합(부모 _assign 의 지도 부분과 같음)
    def _assign_map(self, s_map, pmap):
        dec = self.head.onedecoder_head
        nm = len(dec.map_reg_weights)
        map_gt = dec.map_sampler.pack_gt(pmap["labels"], pmap["lines"], s_map["prediction"][0].device)
        if map_gt is None:
            raise RuntimeError("지도 표본기 일괄 경로가 지원되지 않는 설정")
        m_prob = pmap["prob"].flatten(0, 1)
        jobs = []
        for l in self._layer_ids(len(s_map["classification"])):
            cls, reg = s_map["classification"][l], s_map["prediction"][l][..., :nm]
            jobs.append((l, self._map_prepare_soft(dec.map_sampler, cls, reg, pmap["labels"], map_gt, m_prob)))
        S = dec.map_sampler
        flat = gather_to_host([c for _, st in jobs for c in st["costs"]])
        off, mats, spans = 0, [], []
        for _, st in jobs:
            n = len(st["costs"])
            m = S.cost_mats(st, flat[off:off + n]); off += n
            spans.append((len(mats), len(mats) + len(m))); mats.extend(m)
        assigns = lsa_many(mats)
        arrs, aspans = [], []
        for (_, st), sp in zip(jobs, spans):
            a = S.index_arrays(st, assigns[sp[0]:sp[1]])
            aspans.append((len(arrs), len(arrs) + len(a))); arrs.extend(a)
        devs = to_device_async_many(arrs, map_gt["sid"].device) if arrs else []
        out = []
        for (l, st), sp, asp in zip(jobs, spans, aspans):
            dv = devs[asp[0]:asp[1]]
            tgt = S.build(st, assigns[sp[0]:sp[1]], dv)
            out.append((l, tgt, dv[0], dv[1]))
        return out, m_prob

    def _distill_losses(self, model_outs, t):
        dec = self.head.onedecoder_head
        map_out = model_outs[1]
        pmap = self._pseudo_map(t)
        jobs, m_prob = self._assign_map(map_out, pmap)
        m_score = pmap["score"].flatten()
        m_norm = pmap["score"].sum().clamp(min=1.0)
        out = dict(distill_loss_map_cls=0.0, distill_loss_map_line=0.0)
        last = len(map_out["classification"]) - 1
        for l, tgt, rows, gidx in jobs:
            cls = map_out["classification"][l].float()
            reg = map_out["prediction"][l][..., :len(dec.map_reg_weights)].float()
            B, Nq, C = cls.shape
            target = torch.zeros(B * Nq, C, dtype=cls.dtype, device=cls.device)
            target[rows] = m_prob[gidx]
            out["distill_loss_map_cls"] = out["distill_loss_map_cls"] + \
                self.d_w_map_cls * _soft_focal(cls.flatten(0, 1), target, self.d_gamma) / m_norm
            _, line_t, line_w = tgt
            s = reg.flatten(0, 1)[rows]
            lt = line_t.flatten(0, 1)[rows]
            w = line_w.flatten(0, 1)[rows] * m_score[gidx][:, None]
            pn = m_score[gidx].sum().clamp(min=1.0)
            ll = dec.loss_map_reg(s, lt, weight=w, avg_factor=pn, prefix="d_", suffix="")
            out["distill_loss_map_line"] = out["distill_loss_map_line"] + self.d_w_map_line * ll["d_loss_line"]
            if l == last:
                with torch.no_grad():
                    sp = cls.flatten(0, 1)[rows].sigmoid().max(-1).values
                    conf = sp > 0.5
                    junk = m_prob[gidx].max(-1).values < 0.1
                    out["distill_t_map_conf_junk_frac"] = (conf & junk).float().sum() / conf.float().sum().clamp(min=1.0)
        for k in ("distill_loss_map_cls", "distill_loss_map_line"):
            if not torch.is_tensor(out[k]):
                raise RuntimeError(f"증류 손실 {k} 가 계산되지 않았다(층 없음)")
        if "distill_t_map_conf_junk_frac" not in out:
            raise RuntimeError("기록 키가 계산되지 않았다(마지막 층 정합 없음 — distill_loss.layers 확인)")
        out["distill_t_map_score_top10"] = pmap["score"][:, :10].mean().detach()
        out["distill_t_map_closed_frac"] = pmap["closed"].float().mean().detach()
        return out
