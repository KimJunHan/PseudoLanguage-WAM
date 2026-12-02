# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 7B config(configs/teacher7b/) CPU 검사. GPU·실제 캐시·학습 없음.
"""검사(모두 통과해야 rc 0):
  A. 원본(2B) config 와 7B config 를 펼친 dict 로 키 단위 대조 — 허용된 차이(교사 캐시 hidden_dim·meta_expect·cache_root,
     qwen_hidden_dim, run_name·load_from·work_dir 의 _q7b)만 있어야 한다.
  B. 7B config 의 qwen_token_attn 설정 그대로 QwenTokenAttn 생성 → 사영 첫 층 입력 3584, 가짜 (B, L, 3584) bf16 교사 토큰으로
     project_kv(사영+유형 임베딩) 모양·유한성(어텐션 본체는 flash-attn CUDA 전용 — 256 차원 뒤라 2B 와 같은 경로). 1536 입력은 실패해야 한다(조용히 넘어가지 않음).
  C. 7B config 의 교사 적재 단계(LoadTeacherCacheNusc/B2D) 그대로, cache_root 만 임시 폴더(가짜 3584 차원 캐시 + _meta·색인)로 바꿔
     적재 → qwen_hidden (1, L_tot, 3584) bf16. 음성 시험: 1536 차원 파일, _meta hidden_dim=1536(2B 캐시)·layer 불일치는 실패해야 한다.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/teacher7b/check_q7b_configs_cpu.py
"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
from teacher_spec import CACHE_ROOT_MAP, TEACHERS  # noqa: E402

D7, D2 = TEACHERS["7b"]["hidden"], TEACHERS["2b"]["hidden"]
ALLOWED_LEAF = ("hidden_dim", "qwen_hidden_dim", "cache_root", "qwen_cache_dir", "run_name", "load_from", "work_dir")
results = []


def ok(name, cond, info=""):
    results.append(dict(name=name, ok=bool(cond), info=str(info)[:400]))
    print(("PASS " if cond else "FAIL ") + name + (f" — {info}" if info else ""), flush=True)


def flat(o, p="", out=None):
    out = {} if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            flat(v, f"{p}.{k}", out)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            flat(v, f"{p}[{i}]", out)
    else:
        out[p] = o
    return out


def allowed(path, a, b):
    leaf = path.rsplit(".", 1)[-1]
    if ".meta_expect." in path and path.endswith((".hidden_dim", ".layer")):
        return a is None and b in (D7, TEACHERS["7b"]["layer"])
    if leaf in ("hidden_dim", "qwen_hidden_dim"):
        return a == D2 and b == D7
    if isinstance(a, str) and isinstance(b, str):
        if leaf in ("run_name",):
            return b == a + "_q7b"
        if leaf in ("load_from", "work_dir", "resume_from"):
            return "_q7b" in b and b.replace("_q7b", "") == a
        return any(o in a for o in CACHE_ROOT_MAP) and any(n in b for n in CACHE_ROOT_MAP.values())
    return False


def check_diff(src, out):
    from mmcv import Config
    a = flat(Config.fromfile(str(REPO / src))._cfg_dict.to_dict())
    b = flat(Config.fromfile(str(REPO / out))._cfg_dict.to_dict())
    bad = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if va != vb and not allowed(k, va, vb):
            bad.append((k, va, vb))
    n = sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))
    ok(f"A diff {out}", not bad, f"허용 차이 {n - len(bad)}개, 비허용 {bad[:5]}")
    return Config.fromfile(str(REPO / out))


def find(o, pred, acc):
    if isinstance(o, dict):
        if pred(o):
            acc.append(o)
        for v in o.values():
            find(v, pred, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            find(v, pred, acc)
    return acc


def check_attn(cfg, tag):
    import torch
    import projects.mmdet3d_plugin  # noqa: F401  레지스트리
    from projects.mmdet3d_plugin.models.decoder.language_fusion.qwen_token_attn import QwenTokenAttn
    qa = find(cfg._cfg_dict.to_dict(), lambda d: "qwen_hidden_dim" in d, [])
    ok(f"B {tag} qwen_token_attn 1개·3584", len(qa) == 1 and qa[0]["qwen_hidden_dim"] == D7, [d.get("qwen_hidden_dim") for d in qa])
    kw = {k: v for k, v in qa[0].items() if k != "type"}
    torch.manual_seed(0)
    m = QwenTokenAttn(**kw).eval()
    first = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear)][0]
    ok(f"B {tag} 사영 첫 층 in_features", first.in_features == D7, first.in_features)
    B, N, L = 2, 1100, 300
    T = kw.get("num_token_types") or 0
    q = torch.randn(B, N, kw.get("embed_dims", 256))
    h = torch.randn(B, L, D7).to(torch.bfloat16)
    msk = torch.ones(B, L, dtype=torch.uint8)
    typ = torch.randint(0, max(T, 1), (B, L)) if T else None
    # 어텐션 본체는 flash-attn(CUDA 전용)이라 CPU 에서는 차원이 바뀌는 부분(project_kv: 사영 + 유형 임베딩)만 돌린다.
    #   project_kv 뒤는 256 차원으로 2B 와 같은 경로(교차 어텐션·게이트 불변).
    with torch.no_grad():
        y, _ = m.project_kv(h, typ, q.dtype)
    ok(f"B {tag} project_kv 모양·유한", tuple(y.shape) == (B, L, kw.get("embed_dims", 256)) and bool(torch.isfinite(y).all()), tuple(y.shape))
    try:
        with torch.no_grad():
            m.project_kv(torch.randn(B, L, D2).to(torch.bfloat16), typ, q.dtype)
        ok(f"B {tag} 1536 입력 거부", False, "통과해 버림")
    except Exception as e:
        ok(f"B {tag} 1536 입력 거부", True, type(e).__name__)
    n_par = sum(p.numel() for p in m.parameters())
    return n_par


def make_fake_cache(root, folders, lens, D, token, layer=18, meta_dim=None, meta_layer=None, extra_meta=None):
    import torch
    root = Path(root)
    (root / "_index").mkdir(parents=True, exist_ok=True)
    for f in folders:
        p = root / f / f"{token}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hidden": torch.randn(lens[f], D).to(torch.bfloat16), "attn_mask": torch.ones(lens[f], dtype=torch.uint8)}, p)
        meta = dict(folder=f, L=lens[f], hidden_dim=meta_dim or D, layer=meta_layer or layer, prompt_mode="B",
                    teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
        meta.update(extra_meta or {})
        json.dump(meta, open(root / f / "_meta.json", "w"))
    with open(root / "_index" / "teacher_A.jsonl", "w") as fh:
        fh.write(json.dumps(dict(token=token, teacher="A", layout_ok=True, constrained_decoding="answer_grammar_v1")) + "\n")


def check_loader(cfg, tag):
    import torch
    from mmdet.datasets.builder import PIPELINES
    import projects.mmdet3d_plugin  # noqa: F401  (등록)
    try:
        import projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading_b2d  # noqa: F401
    except Exception:
        pass
    tl = find(cfg._cfg_dict.to_dict(), lambda d: str(d.get("type", "")).startswith("LoadTeacherCache"), [])
    roots = sorted({d["cache_root"] for d in tl})
    ok(f"C {tag} 교사 단계 전부 3584·_q7b 루트", all(d["hidden_dim"] == D7 for d in tl) and all("_q7b" in r for r in roots), roots)
    t = copy.deepcopy(tl[0])
    folders = t["folders"]
    lens = {f: 5 + i for i, f in enumerate(folders)}
    is_b2d = t["type"] == "LoadTeacherCacheB2D"
    token = "FakeClip_Town01_Route1_Weather1/00000" if is_b2d else "faketoken0001"
    inp = dict(token="x", folder="v1/FakeClip_Town01_Route1_Weather1", frame_idx=2) if is_b2d else dict(token=token)
    with tempfile.TemporaryDirectory() as td:
        make_fake_cache(td, folders, lens, D7, token)
        t["cache_root"] = td
        t2 = {k: v for k, v in t.items()}
        step = PIPELINES.build(t2)
        try:
            out = step(dict(inp))
            h = out["qwen_hidden"].data
            ok(f"C {tag} 적재 모양", tuple(h.shape) == (1, sum(lens.values()), D7) and h.dtype == torch.bfloat16, tuple(h.shape))
        except Exception as e:
            ok(f"C {tag} 적재 모양", False, f"{type(e).__name__}: {e}")
    for name, kw in (("1536 파일", dict(D=D2, meta_dim=D7)), ("_meta hidden_dim 1536", dict(D=D7, meta_dim=D2)),
                     ("_meta layer 20", dict(D=D7, meta_layer=20))):
        with tempfile.TemporaryDirectory() as td:
            make_fake_cache(td, folders, lens, kw.pop("D"), token, **kw)
            t["cache_root"] = td
            try:
                step = PIPELINES.build(dict(t))
                step(dict(inp))
                ok(f"C {tag} 음성: {name} 거부", False, "통과해 버림")
            except Exception as e:
                ok(f"C {tag} 음성: {name} 거부", True, type(e).__name__)


def main():
    os.chdir(REPO)
    man = json.load(open(REPO / "configs/teacher7b/_manifest.json"))
    pars = {}
    for bench, lst in man.items():
        for i, r in enumerate(lst):
            cfg = check_diff(r["src"], r["out"])
            if i == 0 or "train" in r["src"] and "stage2" in r["src"]:
                pars[r["out"]] = check_attn(cfg, r["out"])
                check_loader(cfg, r["out"])
    n_bad = sum(not r["ok"] for r in results)
    rep = dict(n=len(results), n_fail=n_bad, qwen_token_attn_params=pars, results=results)
    out = REPO / "results/teacher7b_prep_20261125/check_q7b_configs_cpu.json"
    json.dump(rep, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"[{'ok' if n_bad == 0 else 'FAIL'}] {len(results) - n_bad}/{len(results)} 통과 → {out}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
