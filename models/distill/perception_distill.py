# 수정(2026-11-23): 사용자 지시 "nuScenes 인지(mAP·NDS·지도·AMOTA) 향상, 추론은 카메라 + 언어 캐시 그대로" — 새 파일.
#   학습 전용 특권 증류(privileged distillation): 동결된 레이더 토큰 모델(교사, 카메라 + 레이더 점, 1단계 EMA)의 마지막 디코더 층
#   검출·지도 예측을 학생(LaQ-AD 언어 모델)의 모든 디코더 층 예측에 헝가리안 정합으로 짝지어 따라가게 한다(DETRDistill 식 예측 증류).
#   설계·근거·비용: docs/nusc_perception_boost_20261123.md.
#   - 학생 = SparseDetector(models/detector.py, 수정 없음) 그대로. 이 클래스는 forward_train 만 바꾼다(부모 본문 + 교사 순전파 + 증류 손실).
#     simple_test(추론)는 부모 것을 그대로 쓴다 — 평가 config 는 기존 v2_teacher/stage2/test_e3_nuim.py(일반 SparseDetector) 를 쓴다.
#   - 교사는 리스트에 담아 하위 모듈 등록 밖에 둔다 → state_dict·체크포인트·EMA·optimizer·init_weights·.cuda()/.train() 에 들어가지 않는다.
#     학생 체크포인트 키는 일반 언어 모델과 같다(새 매개변수 0 개).
#   - 교사는 eval 모드(드롭아웃 없음, GridMask 끔), no_grad, 학생과 같은 증강 입력(영상·투영 행렬)과 같은 시간 스트림을 본다:
#     학습 샘플러의 스트림 그룹(G=6)마다 교사 시간 뱅크도 따로 저장·복원한다(force_stream_groups=True, GRPO 롤아웃과 같은 경로).
#   - 증류 정답 = 교사 마지막 층 예측 중 점수 상위 K 개(검출 K=100: 점수 = max sigmoid × sigmoid(centerness), 평가 디코더와 같은 식;
#     지도 K=50: 점수 = max sigmoid). 정합 비용·정답 부호화는 GT 손실과 같은 표본기(det_sampler·map_sampler)를 그대로 쓴다
#     (교사 상자를 GT 상자 형식으로 되돌려 넣음, 지도는 GT 와 같은 38 순열 형식).
#   - 손실(층마다, combine_layer_loss 처럼 층 합):
#       분류: 연속 정답 focal(QFL, |p − t|^γ · BCE(p, t)) — 짝지어진 학생 쿼리 정답 = 교사 클래스 확률 벡터, 나머지 쿼리 정답 = 0.
#             정규화 = 교사 선택 집합 점수 합(≥ 1).
#       상자: GT 손실과 같은 L1(같은 차원 가중치·클래스별 가중치·barrier 방향 뒤집기 허용) × 교사 점수, 정규화 = 짝 점수 합.
#       지도 선: GT 손실과 같은 LinesL1(정규화 좌표, 같은 순열 중 최소 비용) × 교사 점수.
#     가중치는 사전 규칙 "GT 짝 손실 가중치의 0.5 배"로 고정(val 로 고르지 않음).
#   실패를 조용히 넘기지 않는다: 교사 체크포인트 누락·키 불일치·필요한 입력(레이더 점) 누락·비유한 교사 출력이면 즉시 멈춘다.
import os

import torch
import torch.nn.functional as F
from mmcv import Config
from mmdet.models import DETECTORS, build_detector

from ..detector import SparseDetector
from ..common.box3d import X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, CNS
from ..common.sync_free import gather_to_host, lsa_many, to_device_async_many

__all__ = ["PerceptionDistillSparseDetector"]

_TEACHER_DROP_KEYS = ("qwen_hidden", "qwen_mask", "qwen_type")


def _soft_focal(logits, target, gamma):
    """연속 정답 focal(Quality Focal Loss 형식). logits·target 같은 모양, 합을 돌려준다."""
    p = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * (p - target).abs().pow(gamma)).sum()


@DETECTORS.register_module()
class PerceptionDistillSparseDetector(SparseDetector):
    def __init__(self, distill_teacher, distill_loss, **kwargs):
        super().__init__(**kwargs)
        dl = dict(distill_loss)
        self.d_det_topk = int(dl.pop("det_topk", 100))
        self.d_map_topk = int(dl.pop("map_topk", 50))
        self.d_w_det_cls = float(dl.pop("w_det_cls"))
        self.d_w_det_box = float(dl.pop("w_det_box"))
        self.d_w_map_cls = float(dl.pop("w_map_cls"))
        self.d_w_map_line = float(dl.pop("w_map_line"))
        self.d_gamma = float(dl.pop("gamma", 2.0))
        # 닫힌 선 판정 거리(m): 지도 클래스별 목록 [ped_crossing, divider, boundary] 또는 단일 값
        thr = dl.pop("map_closed_thr", 0.5)
        self.d_map_closed_thr = [float(x) for x in thr] if isinstance(thr, (list, tuple)) else float(thr)
        self.d_layers = dl.pop("layers", "all")
        if dl:
            raise TypeError(f"distill_loss: 알 수 없는 키 {sorted(dl)}")
        # 수정(2026-11-23, 검토 B): 교사 생성이 torch CPU 난수를 소비하지 않게(학생 새 매개변수 초기값 = 기준선 2단계와 같게)
        with torch.random.fork_rng(devices=[]):
            self._teacher = [self._build_teacher(distill_teacher)]   # 리스트 = 하위 모듈 등록(state_dict) 밖
        self._teacher_ready = False

    # ------------------------------------------------------------------ 교사
    @staticmethod
    def _build_teacher(d):
        d = dict(d)
        cfg_path, ck = d.pop("config"), d.pop("checkpoint")
        G = int(d.pop("num_stream_groups"))
        if d:
            raise TypeError(f"distill_teacher: 알 수 없는 키 {sorted(d)}")
        if not os.path.exists(ck):
            raise FileNotFoundError(f"교사 체크포인트 없음: {ck}")
        tcfg = Config.fromfile(cfg_path)
        mcfg = tcfg.model
        mcfg.head.onedecoder_head.num_stream_groups = G
        mcfg.head.onedecoder_head.force_stream_groups = True   # eval 모드에서도 스트림 그룹별 뱅크 저장·복원
        teacher = build_detector(mcfg)
        sd = torch.load(ck, map_location="cpu", weights_only=False)  # 프로젝트 내부 체크포인트(mmcv meta 포함)
        sd = sd.get("state_dict", sd)
        missing, unexpected = teacher.load_state_dict(sd, strict=False)
        buffers = dict(teacher.named_buffers())
        persistent = set(teacher.state_dict().keys())
        bad_unexp = [k for k in unexpected if not (k in buffers and k not in persistent)]
        if missing or bad_unexp:
            raise RuntimeError(f"교사 적재 불일치 missing={missing[:5]}({len(missing)}) unexpected={bad_unexp[:5]}({len(bad_unexp)})")
        teacher.eval()
        teacher.use_grid_mask = False          # eval 에서는 원래 항등이지만, GridMask 가 np.random 을 소비하지 않도록 끈다
        for p in teacher.parameters():
            p.requires_grad_(False)
        if not hasattr(teacher, "sensor_token_encoder"):
            raise TypeError("교사는 SensorTokenSparseDetector(센서 토큰 모델)여야 한다")
        print(f"[distill] 교사 적재: {cfg_path} ← {ck} (비저장 버퍼 무시 {len(unexpected)}개), 스트림 그룹 {G}")
        return teacher

    def _teacher_forward(self, img, data):
        T = self._teacher[0]
        if not self._teacher_ready:
            T.to(img.device)
            if getattr(self, "fp16_enabled", False):
                # 학생은 mmcv wrap_fp16_model(Fp16OptimizerHook)로 fp16_enabled 가 켜진다. 교사는 하위 모듈이 아니라 같은 표시를 직접 켠다
                #   (torch ≥ 1.6 의 wrap_fp16_model 과 같은 동작 — 백본·FPN 만 fp16 autocast, neck bf16 경로 포함). 교사 평가 때와 같은 정밀도.
                for m in T.modules():
                    if hasattr(m, "fp16_enabled"):
                        m.fp16_enabled = True
            self._teacher_ready = True
        T.eval()
        key = T.sensor_token_encoder.points_key
        if key not in data:
            raise KeyError(f"증류 교사 입력 '{key}' 가 학습 데이터에 없다(학습 파이프라인 레이더 점 읽기·Collect keys 확인)")
        tdata = {k: v for k, v in data.items() if k not in _TEACHER_DROP_KEYS}
        with torch.no_grad():
            fm = T.extract_feat(img)
            tdata = T._maybe_extract_bev(tdata)
            tdata = T._maybe_load_qwen_cache(tdata)      # 센서 토큰
            det, mp = T.head(img, fm, tdata)[:2]
        out = dict(det_cls=det["classification"][-1].float(), det_reg=det["prediction"][-1].float(),
                   det_q=None if det["quality"][-1] is None else det["quality"][-1].float(),
                   map_cls=mp["classification"][-1].float(), map_reg=mp["prediction"][-1].float())
        # 수정(2026-11-23, 검토 A): 유한성 검사를 한 번의 호스트 동기화로(5 회 → 1 회). 실패 시 어느 출력인지 그때만 찾는다.
        vals = [v for v in out.values() if v is not None]
        if not bool(torch.stack([torch.isfinite(v).all() for v in vals]).all()):
            bad = [k for k, v in out.items() if v is not None and not torch.isfinite(v).all()]
            raise FloatingPointError(f"교사 출력 {bad} 가 유한하지 않다")
        return out

    # ------------------------------------------------------------------ 증류 정답(교사 상위 K)
    def _pseudo_det(self, t):
        cls, reg = t["det_cls"], t["det_reg"]
        prob = cls.sigmoid()
        score = prob.max(-1).values
        if t["det_q"] is not None:
            score = score * t["det_q"][..., CNS].sigmoid()
        K = min(self.d_det_topk, score.shape[1])
        s, idx = score.topk(K, dim=1)                                         # (B, K)
        p = torch.gather(prob, 1, idx[..., None].expand(-1, -1, prob.shape[-1]))
        r = torch.gather(reg, 1, idx[..., None].expand(-1, -1, reg.shape[-1]))
        yaw = torch.atan2(r[..., SIN_YAW], r[..., COS_YAW])
        box = torch.cat([r[..., X:Z + 1], r[..., W:H + 1].exp(), yaw[..., None], r[..., VX:VY + 1]], dim=-1)   # GT 형식 (B, K, 9)
        labels = p.argmax(-1)
        return dict(score=s, prob=p, labels=[l for l in labels], boxes=[b for b in box])

    def _permute_lines(self, pts, labels):
        """교사 선 (K, 20, 2) → GT 와 같은 순열 형식 (K, 38, 40) (models/loader/pipelines/vectorize.py permute_line 과 같은 규칙).
        닫힌 선(시작·끝 거리 < map_closed_thr[클래스] m): 끝점 뺀 19 점의 순환 이동 19 × 방향 2, 끝에 시작점 복제.
        열린 선: 정방향·역방향 2 개 + 나머지 36 개는 1e5 채움."""
        K, P, _ = pts.shape
        n = P - 1
        thr = self.d_map_closed_thr
        if isinstance(thr, list):
            thr = torch.tensor(thr, dtype=pts.dtype, device=pts.device)[labels]
        closed = (pts[:, 0] - pts[:, -1]).norm(dim=-1) < thr
        base = pts[:, :-1]                                                    # (K, 19, 2)
        ar = torch.arange(n, device=pts.device)
        roll_idx = (ar[None, :] - ar[:, None]) % n                            # [s, i] = (i − s) mod n  (np.roll 과 같음)
        fwd = base[:, roll_idx]                                               # (K, 19, 19, 2)
        bwd = base.flip(1)[:, roll_idx]
        cl = torch.cat([fwd, bwd], dim=1)                                     # (K, 38, 19, 2)
        cl = torch.cat([cl, cl[:, :, :1]], dim=2)                             # (K, 38, 20, 2)
        op = torch.full_like(cl, 1e5)
        op[:, 0] = pts
        op[:, 1] = pts.flip(1)
        out = torch.where(closed[:, None, None, None], cl, op)
        return out.flatten(2, 3), closed

    def _pseudo_map(self, t):
        cls, reg = t["map_cls"], t["map_reg"]
        prob = cls.sigmoid()
        score = prob.max(-1).values
        K = min(self.d_map_topk, score.shape[1])
        s, idx = score.topk(K, dim=1)
        p = torch.gather(prob, 1, idx[..., None].expand(-1, -1, prob.shape[-1]))
        r = torch.gather(reg, 1, idx[..., None].expand(-1, -1, reg.shape[-1]))
        B = r.shape[0]
        labels = p.argmax(-1)
        lines, closed = [], []
        for b in range(B):
            l, c = self._permute_lines(r[b].reshape(K, -1, 2), labels[b])
            lines.append(l); closed.append(c)
        return dict(score=s, prob=p, labels=[l for l in labels], lines=lines, closed=torch.stack(closed))

    # ------------------------------------------------------------------ 정합(GT 손실과 같은 표본기, 동기화 1 회)
    def _assign(self, s_det, s_map, pdet, pmap):
        dec = self.head.onedecoder_head
        jobs = []
        nd = len(dec.det_reg_weights)
        nm = len(dec.map_reg_weights)
        det_gt = dec.det_sampler.pack_gt(pdet["labels"], pdet["boxes"], s_det["prediction"][0].device)
        map_gt = dec.map_sampler.pack_gt(pmap["labels"], pmap["lines"], s_map["prediction"][0].device)
        if map_gt is None:
            raise RuntimeError("지도 표본기 일괄 경로가 지원되지 않는 설정 — 증류 정답 형식 확인")
        for l in self._layer_ids(len(s_det["classification"])):
            cls, reg = s_det["classification"][l], s_det["prediction"][l][..., :nd]
            jobs.append(("det", l, dec.det_sampler, dec.det_sampler.prepare(cls, reg, pdet["labels"], pdet["boxes"], gt=det_gt)))
        for l in self._layer_ids(len(s_map["classification"])):
            cls, reg = s_map["classification"][l], s_map["prediction"][l][..., :nm]
            jobs.append(("map", l, dec.map_sampler, dec.map_sampler.prepare(cls, reg, pmap["labels"], pmap["lines"], gt=map_gt)))
        flat = gather_to_host([c for *_, st in jobs for c in st["costs"]])
        off, mats, spans = 0, [], []
        for _, _, sampler, st in jobs:
            n = len(st["costs"])
            host = flat[off:off + n]; off += n
            m = sampler.cost_mats(st, host)
            spans.append((len(mats), len(mats) + len(m))); mats.extend(m)
        assigns = lsa_many(mats)
        arrs, aspans = [], []
        for (_, _, sampler, st), sp in zip(jobs, spans):
            a = sampler.index_arrays(st, assigns[sp[0]:sp[1]])
            aspans.append((len(arrs), len(arrs) + len(a))); arrs.extend(a)
        devs = to_device_async_many(arrs, det_gt["sid"].device) if arrs else []
        saved = getattr(dec.det_sampler, "indices", None)   # GT 손실(loss_det)이 쓴 값 보존 — build 가 덮어쓴다
        out = []
        for (task, l, sampler, st), sp, asp in zip(jobs, spans, aspans):
            dv = devs[asp[0]:asp[1]]
            tgt = sampler.build(st, assigns[sp[0]:sp[1]], dv)
            if task == "det":
                flat_rows, gidx = dv[2], dv[3]
            else:
                flat_rows, gidx = dv[0], dv[1]
            out.append((task, l, tgt, flat_rows, gidx))
        dec.det_sampler.indices = saved
        return out

    def _layer_ids(self, n):
        if self.d_layers == "all":
            return list(range(n))
        if self.d_layers == "last":
            return [n - 1]
        raise ValueError(f"distill_loss.layers 는 'all' 또는 'last' (받은 값 {self.d_layers!r})")

    # ------------------------------------------------------------------ 손실
    def _distill_losses(self, model_outs, t):
        dec = self.head.onedecoder_head
        det_out, map_out = model_outs[0], model_outs[1]
        pdet, pmap = self._pseudo_det(t), self._pseudo_map(t)
        jobs = self._assign(det_out, map_out, pdet, pmap)
        d_prob = pdet["prob"].flatten(0, 1); d_score = pdet["score"].flatten()
        m_prob = pmap["prob"].flatten(0, 1); m_score = pmap["score"].flatten()
        d_norm = pdet["score"].sum().clamp(min=1.0)
        m_norm = pmap["score"].sum().clamp(min=1.0)
        det_gt_box = None
        nd = len(dec.det_reg_weights)
        reg_w = torch.tensor(dec.det_reg_weights, dtype=torch.float32, device=d_prob.device)
        allow_rev = getattr(dec.loss_det_reg, "cls_allow_reverse", None)
        out = dict(distill_loss_det_cls=0.0, distill_loss_det_box=0.0, distill_loss_map_cls=0.0, distill_loss_map_line=0.0)
        for task, l, tgt, rows, gidx in jobs:
            if task == "det":
                cls = det_out["classification"][l].float()
                reg = det_out["prediction"][l][..., :nd].float()
                B, Nq, C = cls.shape
                target = torch.zeros(B * Nq, C, dtype=cls.dtype, device=cls.device)
                target[rows] = d_prob[gidx]
                out["distill_loss_det_cls"] = out["distill_loss_det_cls"] + \
                    self.d_w_det_cls * _soft_focal(cls.flatten(0, 1), target, self.d_gamma) / d_norm
                _, box_t, box_w = tgt
                s = reg.flatten(0, 1)[rows]
                bt = box_t.flatten(0, 1)[rows].clone()
                bw = box_w.flatten(0, 1)[rows]
                lab = pdet["labels"]
                lab_flat = torch.cat(lab)[gidx]
                if allow_rev is not None:
                    rev = (F.cosine_similarity(bt[:, SIN_YAW:COS_YAW + 1], s[:, SIN_YAW:COS_YAW + 1], dim=-1) < 0) & \
                        torch.isin(lab_flat, torch.as_tensor(allow_rev, device=lab_flat.device))
                    bt[:, SIN_YAW:COS_YAW + 1] = torch.where(rev[:, None], -bt[:, SIN_YAW:COS_YAW + 1], bt[:, SIN_YAW:COS_YAW + 1])
                w = bw * reg_w * d_score[gidx][:, None]
                pn = d_score[gidx].sum().clamp(min=1.0)
                out["distill_loss_det_box"] = out["distill_loss_det_box"] + \
                    self.d_w_det_box * dec.loss_det_reg.loss_box(s, bt, weight=w, avg_factor=pn)
            else:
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
        for k, v in out.items():
            if not torch.is_tensor(v):
                raise RuntimeError(f"증류 손실 {k} 가 계산되지 않았다(층 없음)")
        # 기록용(손실 아님: 키에 'loss' 없음)
        out["distill_t_det_score_top10"] = pdet["score"][:, :10].mean().detach()
        out["distill_t_map_closed_frac"] = pmap["closed"].float().mean().detach()
        return out

    # ------------------------------------------------------------------ 학습 순전파(부모 본문 + 교사 + 증류)
    def forward_train(self, img, **data):
        t_out = self._teacher_forward(img, data)          # 학생 GridMask(제자리 아님)·언어 준비보다 먼저, 같은 증강 입력
        feature_maps, depths = self.extract_feat(img, True, data)
        data = self._maybe_extract_bev(data)
        data = self._maybe_load_qwen_cache(data)
        model_outs = self.head(img, feature_maps, data)
        output = self.head.loss(model_outs, data)
        if depths is not None and "gt_depth" in data:
            output["loss_dense_depth"] = self.depth_branch.loss(depths, data["gt_depth"])
        output.update(self._distill_losses(model_outs, t_out))
        return output
