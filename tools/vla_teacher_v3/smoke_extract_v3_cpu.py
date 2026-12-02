# 수정(2026-12-01): 교사 재생성 v3 — 추출 스크립트 CPU 스모크(소형 무작위 Qwen2-VL, 실제 토크나이저·실제 영상·실제 v3 자료).
"""검사: (1) 따뜻한 시작 base 규칙으로 교사 사슬 검사 통과, (2) Q1·Q2 각 2 표본 문법 제약 생성 → 파싱·layout_ok,
(3) 폴더 파일 모양 = (L, 1536 아님 — 소형 모델 D), _meta.json L·qtype, 색인 분리(_index / _index_far), (4) 재실행 시 건너뜀.
출력 폴더는 scratchpad(인자) — 실제 캐시 경로에 쓰지 않는다."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import torch  # noqa: E402
import sft_common as S  # noqa: E402
import sft_v3 as SV  # noqa: E402

V2_TEACHER = "/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_foldA_qa"


def main():
    work = Path(sys.argv[1]); work.mkdir(parents=True, exist_ok=True)
    tiny = work / "tiny_teacher"
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    proc = S.make_processor(V2_TEACHER, S.PIXELS)
    tok = proc.tokenizer
    cfg = Qwen2VLConfig.from_pretrained(S.BASE_QWEN)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 4
    cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
    cfg.rope_scaling = {"type": "mrope", "rope_type": "default", "mrope_section": [2, 3, 3]}
    vc = cfg.vision_config
    vc.depth, vc.embed_dim, vc.num_heads, vc.hidden_size, vc.mlp_ratio = 1, 32, 2, 64, 2
    cfg.tie_word_embeddings = True
    torch.manual_seed(0)
    m = Qwen2VLForConditionalGeneration(cfg).float(); m.tie_weights()
    S.resize_for_tokens(m, len(tok))
    m.save_pretrained(tiny); proc.save_pretrained(tiny)
    meta = json.load(open(Path(V2_TEACHER) / "teacher_meta.json"))
    meta.pop("grpo", None)
    meta.update(base=V2_TEACHER, base_chain=SV.base_chain_info_v3(V2_TEACHER, "A"),
                data_dir=str(S.REPO / "data/vla_teacher/v3"), merged_from="smoke(tiny random)", merged_dtype="fp32",
                smoke_note="tiny random model — smoke_extract_v3_cpu.py")
    json.dump(meta, open(tiny / "teacher_meta.json", "w"), indent=1)
    out = work / "laq_cache_v3_smoke"
    if out.exists():
        shutil.rmtree(out)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(S.REPO), OPENBLAS_CORETYPE="SkylakeX",
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")   # CPU 공유(부하 180+/128 코어) — 스레드 과다 방지
    res = {}
    for qt in ("main", "far"):
        for rep in (1, 2):
            cmd = [sys.executable, str(Path(HERE) / "extract_teacher_cache_v3.py"), "--teacher", "A", "--model", str(tiny),
                   "--qtype", qt, "--out_root", str(out), "--max_samples", "2", "--batch", "2", "--fwd_batch", "1",
                   "--dtype", "fp32", "--device", "cpu", "--max_train_answers", "300"]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=str(S.REPO))
            tail = (p.stdout + p.stderr).strip().splitlines()[-4:]
            print(f"[{qt} run{rep}] rc {p.returncode}\n  " + "\n  ".join(tail), flush=True)
            res[f"{qt}_run{rep}_rc"] = p.returncode
    idx = [json.loads(l) for l in open(out / "_index/teacher_A.jsonl")]
    idxf = [json.loads(l) for l in open(out / "_index_far/teacher_A.jsonl")]
    res["index_main"] = [(e["token"][:8], e["layout_ok"], e["parse_ok"]) for e in idx]
    res["index_far"] = [(e["token"][:8], e["layout_ok"], e["parse_ok"]) for e in idxf]
    shapes = {}
    for k in ("context", "detection", "tracking", "motion", "map", "plan", "action", "more", "far"):
        f = sorted((out / k).glob("*.pt"))
        d = torch.load(f[0], weights_only=True)
        shapes[k] = (len(f), tuple(d["hidden"].shape), json.load(open(out / k / "_meta.json"))["L"])
    res["shapes"] = shapes
    res["ok"] = (all(v == 0 for k, v in res.items() if k.endswith("_rc")) and len(idx) == 2 and len(idxf) == 2
                 and all(e["layout_ok"] for e in idx + idxf) and all(s[0] == 2 and s[1][0] == s[2] for s in shapes.values()))
    print(json.dumps(res, indent=1))
    json.dump(res, open(S.REPO / "results/teacher_regen_v3_20261201/smoke_extract_v3_cpu.json", "w"), indent=1)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
