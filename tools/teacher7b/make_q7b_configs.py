# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 최종 학습·평가 체인의 학생 config 를 7B 교사용으로 펼쳐 쓴다(기존 config 불변).
"""각 원본 config 를 mmcv Config.fromfile 로 읽어(상속 전부 해제) 아래만 바꾼 뒤 configs/teacher7b/<원본 상대경로> 로 저장한다.
  (1) LoadTeacherCache* 파이프라인 단계(teacher_loader·train/test/val pipeline 안 모든 사본): hidden_dim 1536 → 3584,
      cache_root → teacher_spec.CACHE_ROOT_MAP(…_q7b), meta_expect 에 폴더마다 hidden_dim=3584·layer=18 추가
      (7B 캐시 _meta.json 이 이 값을 가져야 적재 — 2B 캐시를 실수로 물리면 초기화에서 실패).
  (2) model…qwen_token_attn.qwen_hidden_dim 1536 → 3584 (사영 첫 층 Linear(3584→512); 나머지 구조 동일).
  (3) 문자열 안 캐시 루트(teacher_cache_root·qwen_cache_dir 등)를 같은 표로 치환.
  (4) run_name·load_from·work_dir 의 results/<run> → results/<run>_q7b (반복 수 이름은 그대로 — 7B 런이 같은 일정이면 같은 iter.
      다르면 실행 전에 고칠 것; 생성기는 load_from 대상이 아직 없음을 보고만 한다).
mmcv 의 리스트 상속은 통째 교체라 '얇은 상속 config' 로는 파이프라인 안 교사 단계를 바꿀 수 없다 → 펼친(flatten) config 를 쓴다.
원본과의 차이는 check_q7b_configs_cpu.py 가 키 단위로 대조한다(위 4 종 외 차이 0 이어야 통과).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/teacher7b/make_q7b_configs.py [--force]
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from teacher_spec import CACHE_ROOT_MAP, TEACHERS  # noqa: E402

REPO = HERE.parents[1]
OUT_DIR = REPO / "configs/teacher7b"
SPEC = TEACHERS["7b"]
OLD_D, NEW_D = TEACHERS["2b"]["hidden"], SPEC["hidden"]
SUFFIX = SPEC["cache_suffix"]

# 벤치마크별 최종 체인 config(2026-11-25 기준, TODO·체인 스크립트에서 확인)
CONFIGS = {
    "nuscenes": [
        "configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py",
        "configs/nuscenes/v2_teacher/stage1/test_e3_nuim_ddp4.py",
        "configs/nuscenes/v2_teacher/stage2/train_e3_nuim.py",
        "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py",
        "configs/nuscenes/v2_teacher/stage2/test_e3_nuim_splat.py",
        "configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_target_base.py",
        "configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_mcmc.py",
    ],
    "navsim": [
        "configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py",
        "configs/navsim/v2_teacher/stage1/test_e3_nuim_gtfilt_vz0_b32.py",
        "configs/navsim/v2_teacher/stage2/train_e3_nuim_gtfilt_vz0_b32.py",
        "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py",
        "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32_tailfix_20261119.py",
        "configs/navsim/v2_teacher/stage2/mcmc_sft_vz0_b32/sft_target_base.py",
        "configs/navsim/v2_teacher/stage2/mcmc_sft_vz0_b32/sft_mcmc.py",
    ],
    "b2d": [
        "configs/b2d/v2_teacher/stage1/train_e3_nuim.py",
        "configs/b2d/v2_teacher/stage1/train_e3_nuim_ddp2_b32.py",
        "configs/b2d/v2_teacher/stage1/test_e3_nuim.py",
        "configs/b2d/v2_teacher/stage2/train_e3_nuim.py",
        "configs/b2d/v2_teacher/stage2/test_e3_nuim.py",
        "configs/b2d/v2_teacher/stage2/test_e3_nuim_tailfix_20261119.py",
        "configs/b2d/v2_teacher/stage2/mcmc_sft/sft_target_base.py",
        "configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py",
    ],
}


def map_str(s, changes, path):
    new = s
    for old in sorted(CACHE_ROOT_MAP, key=len, reverse=True):
        for pre in ("./", "", "/home1/irteam/data-vol1/src/HiP-AD/", "/home1/irteam/data-vol1/src/HiP-AD_refactor/"):
            o = pre + old
            if new == o or new.startswith(o + "/"):
                new = pre + CACHE_ROOT_MAP[old] + new[len(o):]
                break
        if new != s:
            break
    if new != s:
        changes.append((path, "cache_root", s, new))
    return new


def run_suffix(s):
    """'./results/<run>/<file>' → './results/<run>_q7b/<file>'."""
    for pre in ("./results/", "results/"):
        if s.startswith(pre):
            rest = s[len(pre):]
            run, sep, tail = rest.partition("/")
            if run.endswith(SUFFIX):
                return s
            return pre + run + SUFFIX + sep + tail
    return s


def transform(o, path, changes):
    if isinstance(o, dict):
        o = dict(o)
        t = o.get("type")
        if isinstance(t, str) and t.startswith("LoadTeacherCache"):
            if o.get("hidden_dim") != OLD_D:
                raise SystemExit(f"{path}: hidden_dim {o.get('hidden_dim')} != {OLD_D}")
            o["hidden_dim"] = NEW_D
            changes.append((path, "hidden_dim", OLD_D, NEW_D))
            me = copy.deepcopy(o.get("meta_expect") or {})
            for f in o.get("folders") or []:
                me.setdefault(f, {})
                me[f]["hidden_dim"] = NEW_D
                me[f]["layer"] = SPEC["layer"]
            o["meta_expect"] = me
            changes.append((path, "meta_expect+", None, f"hidden_dim={NEW_D}, layer={SPEC['layer']}"))
        if "qwen_hidden_dim" in o:
            if o["qwen_hidden_dim"] != OLD_D:
                raise SystemExit(f"{path}: qwen_hidden_dim {o['qwen_hidden_dim']} != {OLD_D}")
            o["qwen_hidden_dim"] = NEW_D
            changes.append((path, "qwen_hidden_dim", OLD_D, NEW_D))
        return {k: transform(v, f"{path}.{k}", changes) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(transform(v, f"{path}[{i}]", changes) for i, v in enumerate(o))
    if isinstance(o, str):
        return map_str(o, changes, path)
    return o


def convert(src, force=False):
    from mmcv import Config
    cfg = Config.fromfile(str(REPO / src))
    d = cfg._cfg_dict.to_dict()
    changes = []
    d = transform(d, "", changes)
    for k in ("run_name", "load_from", "work_dir", "resume_from"):
        v = d.get(k)
        if isinstance(v, str):
            nv = (v + SUFFIX if not v.endswith(SUFFIX) else v) if k == "run_name" else run_suffix(v)
            if nv != v:
                d[k] = nv
                changes.append((f".{k}", k, v, nv))
    rel = Path(src).relative_to("configs")
    out = OUT_DIR / rel
    if out.exists() and not force:
        raise SystemExit(f"{out} 이미 있음(--force)")
    out.parent.mkdir(parents=True, exist_ok=True)
    body = Config(d).pretty_text
    head = (f"# 수정(2026-11-25): 교사 7B 전환 준비 — tools/teacher7b/make_q7b_configs.py 가 {src} 를 펼쳐 만든 7B 교사판(손으로 고치지 말 것).\n"
            f"#   바뀐 것: 교사 캐시 hidden_dim·qwen_hidden_dim {OLD_D}→{NEW_D}, 캐시 루트 *_q7b, meta_expect(hidden_dim·layer), run_name·load_from *_q7b.\n"
            f"#   교사 = Qwen2-VL-7B-Instruct(층 {SPEC['layer']}/{SPEC['layers']}). 원본(2B) config 는 그대로 — 2B 결과 재현용.\n")
    out.write_text(head + body)
    lf = d.get("load_from")
    lf_exists = bool(lf) and (REPO / lf).exists()
    return dict(src=src, out=str(out.relative_to(REPO)), n_changes=len(changes), load_from=lf, load_from_exists=lf_exists,
                run_name=d.get("run_name"), changes=[list(map(str, c)) for c in changes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO)
    rep = {}
    for bench, lst in CONFIGS.items():
        rep[bench] = []
        for src in lst:
            r = convert(src, a.force)
            rep[bench].append(r)
            print(f"[{bench}] {src} → {r['out']} (변경 {r['n_changes']}, load_from={r['load_from']} 있음={r['load_from_exists']})", flush=True)
    p = OUT_DIR / "_manifest.json"
    json.dump(rep, open(p, "w"), ensure_ascii=False, indent=1)
    print("[ok]", p)


if __name__ == "__main__":
    main()
