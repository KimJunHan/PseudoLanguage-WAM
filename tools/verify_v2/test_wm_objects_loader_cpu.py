# 수정(2026-11-26): 사용자 결정 "통합 세계 모델 교사 캐시 → 학생 재학습" — wm_objects(유형 7) 로더 CPU 검사. 새 파일.
"""합성 캐시(임시 폴더)로 LoadTeacherCacheNusc 를 검사한다. 하나라도 실패하면 종료 코드 1.
  1) 7 폴더(기본) 출력이 확장 전 규칙과 같다: 유형 번호 0..6, 마스크 전부 1, 길이 = 폴더 길이 합.
  2) 7 폴더 + wm_objects: 유형 7 이 끝에 붙고, 물체 K 개 표본은 마스크 앞 K 개만 1, 물체 0 개 표본은 wm 구간 마스크 전부 0.
  3) mmcv collate(stack=True, pad_dims=None) 뒤 배치 마스크가 표본별 마스크와 같다(패딩 0 이 보존된다).
  4) 순서 위반(wm_objects 를 앞에), 모르는 폴더, _meta L 과 다른 길이, 마스크 값 2 → 예외.
  5) 실제 캐시의 7 폴더 config(configs/nuscenes/v2_teacher/stage1/train.py)가 여전히 같은 폴더 목록을 쓴다.
"""
import json
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import (  # noqa: E402
    LoadTeacherCacheNusc, TEACHER_CACHE_FOLDERS, TEACHER_CACHE_FOLDERS_EXT)
from mmcv.parallel import collate  # noqa: E402

FAIL = []


def check(name, ok, info=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name} {info}")
    if not ok:
        FAIL.append(name)


def expect_raise(name, exc, fn):
    try:
        fn()
    except exc as e:
        check(name, True, f"({type(e).__name__}: {str(e)[:80]})")
        return
    except Exception as e:  # 다른 예외도 실패로 기록
        check(name, False, f"다른 예외 {type(e).__name__}: {e}")
        return
    check(name, False, "예외 없음")


def build(root, toks, lens, wm_L, wm_k):
    os.makedirs(os.path.join(root, "_index"))
    with open(os.path.join(root, "_index", "teacher_A.jsonl"), "w") as f:
        for t in toks:
            f.write(json.dumps(dict(token=t, teacher="A", layout_ok=True, constrained_decoding="answer_grammar_v1")) + "\n")
    g = torch.Generator().manual_seed(0)
    for fo, L in lens.items():
        os.makedirs(os.path.join(root, fo))
        json.dump(dict(L=L, hidden_dim=1536), open(os.path.join(root, fo, "_meta.json"), "w"))
        for t in toks:
            torch.save(dict(hidden=torch.randn(L, 1536, generator=g).to(torch.bfloat16), attn_mask=torch.ones(L, dtype=torch.uint8)),
                       os.path.join(root, fo, f"{t}.pt"))
    d = os.path.join(root, "wm_objects")
    os.makedirs(d)
    json.dump(dict(L=wm_L, hidden_dim=1536, layer=18, format="pcgv2_wm", pool="line_mean_l18", teacher_chain_verified=True),
              open(os.path.join(d, "_meta.json"), "w"))
    for t in toks:
        k = wm_k[t]
        h = torch.zeros(wm_L, 1536)
        h[:k] = torch.randn(k, 1536, generator=g)
        m = torch.zeros(wm_L, dtype=torch.uint8)
        m[:k] = 1
        torch.save(dict(hidden=h.to(torch.bfloat16), attn_mask=m), os.path.join(d, f"{t}.pt"))


def main():
    check("기존 7 폴더 목록 불변", TEACHER_CACHE_FOLDERS == ("context", "detection", "tracking", "motion", "map", "plan", "action"))
    check("확장 목록 = 7 폴더 + wm_objects(번호 7)", TEACHER_CACHE_FOLDERS_EXT == TEACHER_CACHE_FOLDERS + ("wm_objects",)
          and TEACHER_CACHE_FOLDERS_EXT.index("wm_objects") == 7)
    toks = ["t0", "t1", "t2"]
    lens = {f: 3 + i for i, f in enumerate(TEACHER_CACHE_FOLDERS)}
    wm_L, wm_k = 5, {"t0": 5, "t1": 2, "t2": 0}
    with tempfile.TemporaryDirectory() as root:
        build(root, toks, lens, wm_L, wm_k)
        L7 = sum(lens.values())
        ld7 = LoadTeacherCacheNusc(cache_root=root)
        o7 = [ld7(dict(token=t)) for t in toks]
        want_t7 = torch.cat([torch.full((lens[f],), i) for i, f in enumerate(TEACHER_CACHE_FOLDERS)])
        check("1) 7 폴더: 길이·유형 0..6·마스크 전부 1",
              all(o["qwen_hidden"].data.shape == (1, L7, 1536) and torch.equal(o["qwen_type"].data[0], want_t7)
                  and bool(o["qwen_mask"].data.all()) for o in o7))
        ld8 = LoadTeacherCacheNusc(cache_root=root, folders=list(TEACHER_CACHE_FOLDERS_EXT),
                                   meta_expect={"wm_objects": dict(layer=18, hidden_dim=1536, pool="line_mean_l18",
                                                                   teacher_chain_verified=True)})
        o8 = [ld8(dict(token=t)) for t in toks]
        ok = True
        for t, a, b in zip(toks, o7, o8):
            ok &= torch.equal(b["qwen_hidden"].data[0, :L7], a["qwen_hidden"].data[0])   # 앞 7 폴더는 같은 값
            ok &= torch.equal(b["qwen_type"].data[0, :L7], want_t7) and bool((b["qwen_type"].data[0, L7:] == 7).all())
            m = b["qwen_mask"].data[0]
            ok &= bool(m[:L7].all()) and int(m[L7:].sum()) == wm_k[t] and bool(m[L7:L7 + wm_k[t]].all())
        check("2) 8 폴더: 앞 7 폴더 값 같음·유형 7·물체 K 개만 마스크 1(0 개 표본 = 전부 0)", ok)
        bat = collate([dict(qwen_mask=o["qwen_mask"], qwen_type=o["qwen_type"], qwen_hidden=o["qwen_hidden"]) for o in o8],
                      samples_per_gpu=3)
        bm = bat["qwen_mask"].data[0]   # (B, 1, L)
        check("3) collate 뒤 마스크 보존", tuple(bm.shape) == (3, 1, L7 + wm_L)
              and all(torch.equal(bm[i, 0], o8[i]["qwen_mask"].data[0]) for i in range(3))
              and not bool(bm.bool().all()), str(tuple(bm.shape)))
        expect_raise("4a) 순서 위반 → ValueError", ValueError,
                     lambda: LoadTeacherCacheNusc(cache_root=root, folders=["wm_objects", "context"]))
        expect_raise("4b) 모르는 폴더 → ValueError", ValueError,
                     lambda: LoadTeacherCacheNusc(cache_root=root, folders=["context", "wm_obj"]))
        expect_raise("4c) config 길이 ≠ _meta L → ValueError", ValueError,
                     lambda: LoadTeacherCacheNusc(cache_root=root, folders=["context", "wm_objects"], expect_lens={"wm_objects": 6}))
        p = os.path.join(root, "wm_objects", "t1.pt")
        d = torch.load(p)
        d["attn_mask"][0] = 2
        torch.save(d, p)
        expect_raise("4d) 마스크 값 2 → ValueError", ValueError, lambda: ld8(dict(token="t1")))
        d["attn_mask"] = torch.zeros(wm_L + 1, dtype=torch.uint8)
        d["hidden"] = torch.zeros(wm_L + 1, 1536, dtype=torch.bfloat16)
        torch.save(d, p)
        expect_raise("4e) 표본 길이 ≠ 폴더 L → ValueError", ValueError, lambda: ld8(dict(token="t1")))
    from mmcv import Config
    c = Config.fromfile("configs/nuscenes/v2_teacher/stage1/train.py")
    lds = [s for s in c.data.train.pipeline if s["type"] == "LoadTeacherCacheNusc"]
    check("5) 기존 1단계 config 폴더 = 7 폴더·num_token_types 7",
          len(lds) == 1 and list(lds[0]["folders"]) == list(TEACHER_CACHE_FOLDERS)
          and c.model.head.onedecoder_head.qwen_token_attn.num_token_types == 7)
    print("PASS" if not FAIL else f"FAIL {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
