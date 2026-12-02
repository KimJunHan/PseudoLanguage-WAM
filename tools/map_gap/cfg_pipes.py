# 수정(2026-12-01): 사용자 결정 "C1 진행" — 새 파일. C1 config 가 기준 config 의 파이프라인을 복사해 교사 기하(teacher_l2i)를 더할 때 쓴다.
#   mmcv config 는 리스트를 원소 단위로 합치지 않으므로(통째 교체) 기준 파이프라인을 읽어 고친 사본을 돌려준다(기준 파일은 그대로).
#   바꾸는 것: (1) LoadMultiViewImageFromFiles 바로 뒤 TeacherCamMatNusc(그 다음은 ResizeCropFlipImage 여야 함),
#   (2) Collect keys 에 'teacher_l2i', (3) ctrl 이 있으면 LoadTeacherCacheNusc → LoadTeacherCacheNuscCtrl(mode, map_file). 그 밖은 같다.
import copy


def _fix(pipe, ctrl):
    pipe = copy.deepcopy(list(pipe))
    types = [p["type"] for p in pipe]
    for need in ("LoadMultiViewImageFromFiles", "ResizeCropFlipImage", "LoadTeacherCacheNusc", "Collect"):
        if types.count(need) != 1:
            raise ValueError(f"cfg_pipes: 파이프라인에 {need} 가 {types.count(need)} 개 {types}")
    i = types.index("LoadMultiViewImageFromFiles")
    r = types.index("ResizeCropFlipImage")
    if any(t in ("BBoxRotation",) for t in types[:r]) or r < i:
        raise ValueError(f"cfg_pipes: 예상 밖 순서 {types}")
    pipe.insert(i + 1, dict(type="TeacherCamMatNusc"))
    types = [p["type"] for p in pipe]
    if types[i + 2:].index("ResizeCropFlipImage") != (r - i - 1):
        raise ValueError("cfg_pipes: TeacherCamMatNusc 와 ResizeCropFlipImage 사이 순서 확인 실패")
    c = pipe[types.index("Collect")]
    if "teacher_l2i" in c["keys"]:
        raise ValueError("cfg_pipes: Collect 에 이미 teacher_l2i 가 있다")
    c["keys"] = list(c["keys"]) + ["teacher_l2i"]
    if ctrl is not None:
        t = pipe[types.index("LoadTeacherCacheNusc")]
        t["type"] = "LoadTeacherCacheNuscCtrl"
        t.update(ctrl)
    return pipe


def geo_pipelines(cfg_path, ctrl=None, splits=("train", "val", "test")):
    from mmcv import Config
    cfg = Config.fromfile(cfg_path, import_custom_modules=False)
    out = {}
    for s in splits:
        d = cfg.data.get(s)
        if d is not None and "pipeline" in d:
            out[s] = _fix(d["pipeline"], ctrl)
    return out
