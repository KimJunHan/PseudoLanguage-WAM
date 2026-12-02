# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 검출기.
#   SparseDetector(models/detector.py, 수정 없음) 상속. 경로:
#     카메라 → 백본·FPN ──────────────────────────────────────────────┐
#     언어 캐시(LoadTeacherCacheNusc, LaQ-AD 와 같음) → [QwenTokenAttn 사영 + 유형 임베딩] → 언어 K/V (B, 2369, 256)
#        → PseudoSensorBEVGenerator(BEV 쿼리 48×48 ← 언어만; 변형 C 는 카메라도) → 가상 LiDAR/레이더 BEV 토큰 (B, 2304, 256)
#        → compose_kv → data['qwen_hidden'] = [언어 ; 가상 센서] (augment) 또는 [가상 센서] (replace)
#        → 통합 디코더 6 계층의 같은 qwen_attn 자리(게이트 0 초기화) ─┘ → 검출·지도·추적·계획
#   학습에서만 실제 센서 정답(data['pseudo_sensor_target'], 미리 만든 BEV 정답)으로 생성기 손실을 더한다.
#   추론(simple_test)은 카메라 + 언어만 읽는다 — 평가 파이프라인은 LaQ-AD 와 같고 점·레이더를 읽지 않는다.
#   forward_train / simple_test 는 부모 본문과 같은 순서이며, 언어 준비(_maybe_load_qwen_cache) 바로 뒤에 _pseudo_sensor 한 줄,
#   손실에 생성기 손실 한 줄이 더해진 것만 다르다.
#   선택(기본 끔) 특징 증류: distill=dict(<센서>=dict(tokenizer=<SensorBEVTokenizer cfg>, checkpoint=<토큰 모델 ckpt>)) —
#     동결 센서 토큰 인코더(configs/nuscenes/token_{lidar,radar}/e3_nuim 결과)가 실제 점으로 만든 BEV 토큰을 생성 토큰이 따라가게 한다.
#     동결 인코더는 state_dict 밖에 둔다(체크포인트·EMA 에 들어가지 않음). 켜려면 학습 파이프라인에 그 센서의 점 읽기가 있어야 한다.
import torch
from mmdet.models import DETECTORS, build_backbone

from ..detector import SparseDetector
from .token_attn import PseudoSensorTokenAttn

try:
    from ...ops import feature_maps_format
except Exception:  # CPU 시험 환경
    feature_maps_format = None

__all__ = ["PseudoSensorSparseDetector"]


@DETECTORS.register_module()
class PseudoSensorSparseDetector(SparseDetector):
    def __init__(self, pseudo_sensor, distill=None, **kwargs):
        if not kwargs.get("qwen_cache_dir"):
            raise ValueError("PseudoSensorSparseDetector: qwen_cache_dir(언어 융합 ON 표시)가 필요하다")
        if kwargs.get("bev_encoders"):
            raise ValueError("PseudoSensorSparseDetector: bev_encoders(실제 센서 융합)와 함께 쓸 수 없다")
        distill = dict(distill or {})
        pseudo_sensor = dict(pseudo_sensor, distill_sensors=sorted(distill))
        super().__init__(**kwargs)
        self.pseudo_sensor = build_backbone(pseudo_sensor)
        attn = self._attn()
        if not isinstance(attn, PseudoSensorTokenAttn):
            raise TypeError(f"PseudoSensorSparseDetector: qwen_token_attn 이 PseudoSensorTokenAttn 이어야 한다({type(attn).__name__})")
        if attn.embed_dims != self.pseudo_sensor.C:
            raise ValueError(f"embed_dims 불일치 {attn.embed_dims} vs {self.pseudo_sensor.C}")
        if attn.num_token_types and self.pseudo_sensor.pseudo_type_id < attn.num_token_types:
            raise ValueError(f"pseudo_type_id {self.pseudo_sensor.pseudo_type_id} 가 언어 유형 번호 [0, {attn.num_token_types}) 와 겹친다")
        self._distill = []   # [(센서 이름, points_key, 동결 인코더)] — 리스트에 담아 하위 모듈 등록(state_dict) 밖에 둔다
        for name, d in sorted(distill.items()):
            self._distill.append((name, self._build_frozen_tokenizer(name, d)))

    # ------------------------------------------------------------------
    def _attn(self):
        dec = getattr(self.head, "onedecoder_head", None)
        attn = getattr(dec, "qwen_token_attn", None)
        if attn is None:
            raise RuntimeError("PseudoSensorSparseDetector: head.onedecoder_head.qwen_token_attn 이 없다")
        return attn

    @staticmethod
    def _build_frozen_tokenizer(name, d):
        import os
        tok = build_backbone(d["tokenizer"])
        ck = d["checkpoint"]
        if not os.path.exists(ck):
            raise FileNotFoundError(f"distill {name}: 체크포인트 없음 {ck}")
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        pre = d.get("prefix", "sensor_token_encoder.")
        sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        missing, unexpected = tok.load_state_dict(sub, strict=False)
        if missing or unexpected or not sub:
            raise RuntimeError(f"distill {name}: 인코더 적재 불일치 missing={missing[:5]} unexpected={unexpected[:5]} (키 {len(sub)})")
        tok.eval()
        for p in tok.parameters():
            p.requires_grad_(False)
        return tok

    def _camera_feat(self, feature_maps):
        """FPN 최저 해상도 수준 (B, N, C, h, w) — 변형 C 전용."""
        if isinstance(feature_maps, (list, tuple)) and len(feature_maps) == 3 and torch.is_tensor(feature_maps[1]) \
                and feature_maps[1].dim() == 3 and self.use_deformable_func:
            groups = feature_maps_format(feature_maps, inverse=True)
            if len(groups) != 1:
                raise RuntimeError("카메라 해상도가 섞인 입력은 지원하지 않는다")
            return groups[0][-1]
        return feature_maps[-1]

    def _pseudo_sensor(self, data, feature_maps):
        """언어 사영 → 가상 센서 생성 → 디코더 K/V 합성. 반환 (data, 생성 출력)."""
        for k in ("qwen_hidden", "qwen_mask"):
            if k not in data:
                raise RuntimeError(f"PseudoSensorSparseDetector: data 에 {k} 가 없다(LoadTeacherCacheNusc·Collect 확인)")
        attn = self._attn()
        lang_kv, lang_type = attn.project_language(data["qwen_hidden"], data.get("qwen_type"), torch.float32)
        cam = None
        if self.pseudo_sensor.use_camera:
            cam = self.pseudo_sensor.camera_tokens(self._camera_feat(feature_maps), data["projection_mat"], data["image_wh"])
        out = self.pseudo_sensor(lang_kv, data["qwen_mask"], cam)
        kv, m, t = self.pseudo_sensor.compose_kv(lang_kv, data["qwen_mask"], lang_type, out["tokens"])
        data["qwen_hidden"], data["qwen_mask"], data["qwen_type"] = kv, m, t
        return data, out

    def _distill_targets(self, data):
        tt = {}
        for name, tok in self._distill:
            dev = next(self.pseudo_sensor.parameters()).device
            if next(tok.parameters()).device != dev:
                tok.to(dev)
            pts = data[tok.points_key]
            if isinstance(pts, torch.Tensor):
                pts = [pts]
            with torch.no_grad():
                tt[name] = tok([p.float() for p in pts])
        return tt

    # ------------------------------------------------------------------
    def forward_train(self, img, **data):
        feature_maps, depths = self.extract_feat(img, True, data)
        data = self._maybe_extract_bev(data)
        data = self._maybe_load_qwen_cache(data)
        data, ps_out = self._pseudo_sensor(data, feature_maps)          # 가상 센서 생성 + K/V 합성
        model_outs = self.head(img, feature_maps, data)
        output = self.head.loss(model_outs, data)
        if depths is not None and "gt_depth" in data:
            output["loss_dense_depth"] = self.depth_branch.loss(depths, data["gt_depth"])
        if "pseudo_sensor_target" not in data:
            raise KeyError("PseudoSensorSparseDetector: 학습 입력에 pseudo_sensor_target 이 없다(LoadPseudoSensorBEVTargets·Collect 확인)")
        output.update(self.pseudo_sensor.loss(ps_out, data["pseudo_sensor_target"]))
        if self._distill:
            output.update(self.pseudo_sensor.loss_distill(ps_out["tokens"], self._distill_targets(data)))
        return output

    def simple_test(self, img, **data):
        self._maybe_reset_banks(data)
        feature_maps = self.extract_feat(img)
        data = self._maybe_extract_bev(data)
        data = self._maybe_load_qwen_cache(data)
        data, _ = self._pseudo_sensor(data, feature_maps)
        model_outs = self.head(img, feature_maps, data)
        results = self.head.post_process(model_outs, data)
        output = []
        for result in results:
            out_dict = {}
            if "metric_results" in result:
                out_dict["metric_results"] = result.pop("metric_results")
            out_dict["img_bbox"] = result
            output.append(out_dict)
        return output

    @torch.no_grad()
    def predict_pseudo_sensor(self, img, **data):
        """가상 센서 평가 전용(디코더 생략): 반환 (B, 7, H, W) — 정답과 같은 채널(점유 = 확률)."""
        feature_maps = self.extract_feat(img) if self.pseudo_sensor.use_camera else None
        data = self._maybe_load_qwen_cache(data)
        _, out = self._pseudo_sensor(data, feature_maps)
        return self.pseudo_sensor.decode(out)
