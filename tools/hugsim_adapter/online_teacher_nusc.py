# 수정(2026-12-03): HUGSIM 폐쇄루프 타당성 검사 — 새 파일(기존 소스 수정 없음).
"""nuScenes 교사(Qwen2-VL-2B 병합 fold A) 온라인 실행 — 렌더 프레임(메모리 영상)을 받아 7 폴더 은닉을 만든다.

캐시 경로(tools/vla_teacher/extract_teacher_cache_v2.py)와 같은 프롬프트·문법 제약·layer-18 자르기를 쓴다.
엔진은 tools/latency/teacher_latency.py 의 HFEngine(추출과 같은 HF generate 경로) 또는 FastEngine(n2 설정: 문서
docs/latency/teacher_latency.md 에서 HF 배치 1 과 토큰 30/30 동일)을 그대로 import 해 쓴다(복사 아님).
영상은 프레임마다 JPEG(1600x900, 캐시 원본과 같은 형식)로 저장해 경로로 넘긴다 — 엔진이 경로 기반이기 때문이다.

입력 규약(학습 캐시와 같음):
  cams      = 현재 6 캠 경로, Qwen 순서 F, FL, FR, BL, B, BR
  cams_prev = 0.5 s 이전 6 캠(없으면 현재 반복, prev_available=False)
  user 텍스트 = common_v2.join_prompt(build_prompt_parts(명령 id, (속도, 종가속, 요레이트)))  (B안: 자차 상태 줄 포함)
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "tools/vla_teacher", REPO / "tools/latency"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import sft_common as S  # noqa: E402
import answer_grammar as AG  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import common_v2 as C2  # noqa: E402
import teacher_latency as TL  # noqa: E402

QWEN_ORDER = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
CACHE_INSTRUCTION_SHA = "7f89c9a51799fa8864e01649e4059d0536172eff0e9ce14671cffa0703b283b2"  # laq_cache _meta teachers.A


class _Args:
    """teacher_latency 엔진 인자. n2 = f7 + lm_head last (문서 표 n2_lm_last)."""
    def __init__(self, engine):
        self.layer, self.dtype, self.attn = 18, "bf16", "sdpa"
        self.engine = engine
        if engine == "fast":
            self.grammar, self.hidden, self.decode = "gpu", "inloop", "graph_all"
            self.vision, self.prefill, self.prep, self.reuse_prev, self.lm_head = "perimg_graph", "graph", "threads", 1, "last"
        else:
            self.grammar, self.hidden, self.decode = "cpu", "refwd", "eager"
            self.vision, self.prefill, self.prep, self.reuse_prev, self.lm_head = "perimg", "eager", "serial", 0, "all"


class _Setup(TL.Setup):
    """TL.Setup 과 같은 필드. val 표본 대신 첫 렌더 레코드 하나로 초기화한다."""
    def __init__(self, a, first_record):  # noqa: super().__init__ 은 val 표본을 읽으므로 부르지 않고 같은 순서로 채운다
        import torch
        from transformers import Qwen2VLForConditionalGeneration
        self.a = a
        self.ckpt, self.gen_meta = TL.teacher_ckpt("A")
        self.meta = S.load_meta(self.ckpt)
        self.dd = S.resolve_data_dir(None)
        self.fo = self.meta.get("frame_order", "prev_first")
        self.cur_block = range(6, 12) if self.fo == "prev_first" else range(0, 6)
        self.proc = S.make_processor(self.ckpt, self.meta["pixels"])
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.template = LY.answer_template(self.tok)
        self.grammar = AG.load_grammar(self.tok, data_dir=self.dd)
        ids_of = self.tok.convert_tokens_to_ids
        self.IMG, self.VEND, self.IMEND, self.EOT = (ids_of("<|image_pad|>"), ids_of("<|vision_end|>"),
                                                     ids_of("<|im_end|>"), ids_of("<|endoftext|>"))
        self.dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
        t0 = time.time()
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(self.ckpt, torch_dtype=self.dt,
                                                                    attn_implementation=a.attn)
        self.model.to("cuda").eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.load_s = time.time() - t0
        self.samples = [(None, first_record)]
        self.sys0 = S.system_text(first_record, self.meta["system"])


def ego_values(info, wheelbase=2.7):
    """HUGSIM info → (속도 m/s, 종가속 m/s^2, 요레이트 rad/s, + = 왼쪽).
    HUGSIM 운동학(hug_sim.step): theta += v·tan(steer)/L·dt, 진행방향 (sin θ, cos θ) 가 (x 오른쪽, z 앞) 평면 →
    steer > 0 은 오른쪽 회전. 그래서 왼쪽 양수 요레이트 = −v·tan(steer)/L. L = Lr + Lf = 2.7 (configs/sim/kinematic.yaml)."""
    import math
    v = float(info["ego_velo"])
    a = float(info["accelerate"])
    w = -v * math.tan(float(info["ego_steer"])) / wheelbase
    return max(v, 0.0), a, w


class OnlineTeacherNusc:
    def __init__(self, engine="fast", frame_dir=None):
        self.engine_name = engine
        self.frame_dir = Path(frame_dir)
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.su = None
        self.eng = None
        self.last_cur_paths = None
        self.n_calls = 0

    # ---- 레코드
    def make_record(self, step, cur_paths, prev_paths, cmd_id, ego_vals):
        parts = C2.build_prompt_parts(int(cmd_id), ego_vals)
        if hashlib.sha256(parts["instruction"].encode()).hexdigest() != CACHE_INSTRUCTION_SHA:
            raise RuntimeError("지시문이 캐시 생성 때와 다르다(instruction sha 불일치)")
        user = C2.join_prompt(parts)
        return dict(token=f"hugsim_{step:05d}", scene_token="hugsim", cams=list(cur_paths),
                    cams_prev=list(prev_paths if prev_paths is not None else cur_paths),
                    prev_available=prev_paths is not None, prompt=dict(user=user), prompt_parts=parts)

    def save_frame(self, step, rgb_by_cam):
        """rgb (450,800,3) uint8 → 1600x900 JPEG(Qwen 순서 경로 목록). 캐시 원본(nuScenes JPEG 1600x900)과 같은 형식."""
        import cv2
        d = self.frame_dir / f"{step:05d}"
        d.mkdir(parents=True, exist_ok=True)
        paths = []
        for cam in QWEN_ORDER:
            im = cv2.resize(rgb_by_cam[cam], (1600, 900), interpolation=cv2.INTER_LINEAR)
            p = d / f"{cam}.jpg"
            cv2.imwrite(str(p), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths.append(str(p))
        return paths

    # ---- 실행
    def __call__(self, rec):
        import torch
        t_init = 0.0
        if self.su is None:
            t0 = time.time()
            a = _Args(self.engine_name)
            self.su = _Setup(a, rec)
            self.eng = TL.HFEngine(self.su) if a.engine == "hf" else TL.FastEngine(self.su)
            t_init = time.time() - t0
        prev = ()
        if (self.engine_name == "fast" and self.su.a.reuse_prev and rec["prev_available"]
                and self.last_cur_paths is not None and list(rec["cams_prev"]) == list(self.last_cur_paths)):
            prev = tuple(rec["cams_prev"])   # 앞 교사 호출의 현재 6 장 시각 특징 재사용(같은 파일 = 같은 영상)
        with torch.no_grad():
            if self.engine_name == "fast":
                gen, hs, tm, info = self.eng.run(None, rec, prev)
                if self.n_calls == 0 and any(x in (self.su.a.decode, self.su.a.vision, self.su.a.prefill)
                                             for x in ("graph_all", "perimg_graph", "graph")):
                    tc = time.time()
                    self.eng.capture()
                    tm["capture_s"] = time.time() - tc
            else:
                gen, hs, tm, info = self.eng.run(None, rec)
        ok, _ = self.su.grammar.accepts(gen)
        self.last_cur_paths = list(rec["cams"])
        self.n_calls += 1
        tm["init_s"] = t_init
        tm["reuse_prev"] = bool(prev)
        tm["grammar_ok"] = bool(ok)
        return hs, gen, tm

    def to_student(self, hs):
        """7 폴더 → LoadTeacherCacheNusc 와 같은 (1, L, D) bf16 / mask uint8 / type int64."""
        import torch
        H, M, T = [], [], []
        for tid, f in enumerate(LY.FOLDERS):
            h = hs[f]
            H.append(h)
            M.append(torch.ones(h.shape[0], dtype=torch.uint8))
            T.append(torch.full((h.shape[0],), tid, dtype=torch.long))
        return torch.cat(H, 0)[None], torch.cat(M, 0)[None], torch.cat(T, 0)[None]

    def decode_text(self, gen):
        return self.su.tok.decode(gen)
