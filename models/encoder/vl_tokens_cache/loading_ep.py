# 수정(2026-12-03): 자차 속도 지름길 수정(EP) — 학습 파이프라인 전용 교사 캐시 적재기(새 파일).
#   EP 캐시(tools/ego_shortcut/extract_teacher_cache_ep.py 산출: train 표본 일부의 교사 프롬프트 자차 줄을 'unavailable' 또는
#   다시 뽑은 속도로 바꿔 생성한 캐시)가 있는 표본은 EP 캐시를, 나머지는 원 캐시를 읽는다. 표본 집합은 EP 색인으로 고정(결정적).
#   엄격 검사: EP 매니페스트(_index/ep_manifest_*.jsonl)의 모든 토큰이 EP 색인에 있어야 한다(추출 미완료면 초기화 실패 — 일부만 섞이는 일 없음).
#   검사·형식은 부모 LoadTeacherCacheNusc 를 그대로 쓴다(두 인스턴스: 원 캐시 / EP 캐시). 평가(test) 파이프라인에는 쓰지 않는다.
import glob
import json
import os

from mmdet.datasets.builder import PIPELINES

from .loading import LoadTeacherCacheNusc


@PIPELINES.register_module()
class LoadTeacherCacheNuscEP(object):
    def __init__(self, cache_root, ep_root, **kw):
        self.base = LoadTeacherCacheNusc(cache_root, **kw)
        self.ep = LoadTeacherCacheNusc(ep_root, **kw)
        man = set()
        for fp in sorted(glob.glob(os.path.join(ep_root, "_index", "ep_manifest_*.jsonl"))):
            with open(fp) as fh:
                man |= {json.loads(ln)["token"] for ln in fh if ln.strip()}
        if not man:
            raise FileNotFoundError(f"LoadTeacherCacheNuscEP: {ep_root}/_index/ep_manifest_*.jsonl 이 없다")
        missing = [t for t in man if t not in (self.ep.index or {})]
        if missing:
            raise RuntimeError(f"LoadTeacherCacheNuscEP: EP 매니페스트 {len(man)} 중 {len(missing)} 개가 EP 색인에 없다(추출 미완료) 예: {missing[:3]}")
        self.ep_tokens = man
        for f in self.base.folders:   # 길이가 같아야 표본끼리 묶인다(자차 줄 고정폭)
            if f in self.base.expect_lens and f in self.ep.expect_lens and self.base.expect_lens[f] != self.ep.expect_lens[f]:
                raise ValueError(f"LoadTeacherCacheNuscEP: {f} 길이 원 {self.base.expect_lens[f]} != EP {self.ep.expect_lens[f]}")

    def __call__(self, input_dict):
        return (self.ep if input_dict.get("token") in self.ep_tokens else self.base)(input_dict)
