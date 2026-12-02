# 수정(2026-11-24): 사용자 지시 "언어 1단계 EMA 를 교사로 하는 자기 증류(2단계 인지 손실 억제)" — 새 파일.
#   PerceptionDistillSparseDetector(models/distill/perception_distill.py, 수정 없음)를 상속하고 교사 적재·교사 입력 두 곳만 바꾼다.
#   - 교사 = 일반 언어 모델(SparseDetector, 카메라 + 언어 캐시 토큰) 1단계 EMA. 부모는 센서 토큰 교사를 요구하고(sensor_token_encoder 검사)
#     교사 입력에서 언어 키(qwen_hidden·qwen_mask·qwen_type)를 뺀다 → 여기서는 반대로 언어 키가 반드시 있어야 하고 그대로 넘긴다.
#   - 그 밖(교사를 리스트에 담아 state_dict·체크포인트·EMA·optimizer 밖에 둠, eval 모드·GridMask 끔·no_grad·requires_grad False,
#     스트림 그룹별 시간 뱅크(force_stream_groups), 교사 생성이 CPU 난수를 소비하지 않음(fork_rng), 증류 정답·정합·손실)은 부모 그대로.
#   - 교사 입력 dict 는 학생 입력의 얕은 사본: 교사의 _maybe_load_qwen_cache 가 바꾸는 키(squeeze·dtype 변환 결과)는 사본에만 들어가고
#     학생은 원래 텐서로 자기 언어 준비를 한다(교사 순전파가 학생보다 먼저 — 부모 forward_train 순서 그대로).
#   실패를 조용히 넘기지 않는다: 교사가 언어 모델이 아니거나(qwen_cache_dir 없음·센서 토큰 모델), 체크포인트 키 불일치, 언어 키 누락이면 멈춘다.
import os

import torch
from mmcv import Config
from mmdet.models import DETECTORS, build_detector

from .perception_distill import PerceptionDistillSparseDetector

__all__ = ["LanguageSelfDistillSparseDetector"]

_LANG_KEYS = ("qwen_hidden", "qwen_mask", "qwen_type")


@DETECTORS.register_module()
class LanguageSelfDistillSparseDetector(PerceptionDistillSparseDetector):
    # ------------------------------------------------------------------ 교사(언어 모델)
    @staticmethod
    def _build_teacher(d):
        # 부모 _build_teacher 와 같은 절차(키 검사·strict 적재·비저장 버퍼만 허용·eval·GridMask 끔·동결). 끝의 교사 종류 검사만 다르다.
        d = dict(d)
        cfg_path, ck = d.pop("config"), d.pop("checkpoint")
        G = int(d.pop("num_stream_groups"))
        if d:
            raise TypeError(f"distill_teacher: 알 수 없는 키 {sorted(d)}")
        if not os.path.exists(ck):
            raise FileNotFoundError(f"교사 체크포인트 없음: {ck}")
        tcfg = Config.fromfile(cfg_path)
        mcfg = tcfg.model
        if mcfg.type != "SparseDetector":
            raise TypeError(f"자기 증류 교사는 일반 언어 모델(SparseDetector)이어야 한다(config model.type={mcfg.type})")
        if not mcfg.get("qwen_cache_dir"):
            raise TypeError("자기 증류 교사 config 에 qwen_cache_dir 가 없다(언어 융합 꺼진 모델)")
        mcfg.head.onedecoder_head.num_stream_groups = G
        mcfg.head.onedecoder_head.force_stream_groups = True   # eval 모드에서도 스트림 그룹별 뱅크 저장·복원(부모와 같음)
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
        teacher.use_grid_mask = False
        for p in teacher.parameters():
            p.requires_grad_(False)
        if hasattr(teacher, "sensor_token_encoder"):
            raise TypeError("자기 증류 교사는 센서 토큰 모델이 아니어야 한다(언어 토큰 교사)")
        print(f"[self-distill] 교사 적재: {cfg_path} ← {ck} (비저장 버퍼 무시 {len(unexpected)}개), 스트림 그룹 {G}")
        return teacher

    def _teacher_forward(self, img, data):
        T = self._teacher[0]
        if not self._teacher_ready:
            T.to(img.device)
            if getattr(self, "fp16_enabled", False):
                for m in T.modules():          # 부모와 같음(학생과 같은 정밀도 경로)
                    if hasattr(m, "fp16_enabled"):
                        m.fp16_enabled = True
            self._teacher_ready = True
        T.eval()
        miss = [k for k in _LANG_KEYS if k not in data]
        if miss:
            raise KeyError(f"자기 증류 교사 입력 {miss} 가 학습 데이터에 없다(학습 파이프라인 교사 캐시 읽기·Collect keys 확인)")
        tdata = dict(data)                      # 얕은 사본 — 언어 키 포함(부모는 여기서 언어 키를 뺀다)
        with torch.no_grad():
            fm = T.extract_feat(img)
            tdata = T._maybe_extract_bev(tdata)
            tdata = T._maybe_load_qwen_cache(tdata)      # 언어 캐시 토큰(squeeze·bf16 변환은 사본에만)
            det, mp = T.head(img, fm, tdata)[:2]
        out = dict(det_cls=det["classification"][-1].float(), det_reg=det["prediction"][-1].float(),
                   det_q=None if det["quality"][-1] is None else det["quality"][-1].float(),
                   map_cls=mp["classification"][-1].float(), map_reg=mp["prediction"][-1].float())
        vals = [v for v in out.values() if v is not None]
        if not bool(torch.stack([torch.isfinite(v).all() for v in vals]).all()):
            bad = [k for k, v in out.items() if v is not None and not torch.isfinite(v).all()]
            raise FloatingPointError(f"교사 출력 {bad} 가 유한하지 않다")
        return out
