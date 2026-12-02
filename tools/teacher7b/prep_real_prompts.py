# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 7B 비용 측정(measure_7b_infer.py)에 쓸 '실제 프롬프트' 묶음을 CPU 로 만든다.
"""데이터셋별로 실제 캐시 추출기와 같은 함수(build_messages·build_user_text·load_images 경로·system_text)로
교사 A 배정 표본 앞 N 개의 채팅 텍스트(생성 프롬프트로 끝남)와 영상 경로를 json 으로 저장한다. 모델·GPU 를 쓰지 않는다.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/teacher7b/prep_real_prompts.py --dataset b2d    --out <dir>
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/teacher7b/prep_real_prompts.py --dataset navsim --out <dir>
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/teacher7b/prep_real_prompts.py --dataset nusc   --out <dir>

B2D 는 shim(common_b2d)을 설치하므로 데이터셋마다 별도 프로세스로 돌린다(한 프로세스에서 섞으면 공통 모듈이 바뀐다).
토크나이저는 2B·7B 가 같다(tokenizer.json·vocab·merges·chat_template sha256 동일 — 문서 §2) → 텍스트·토큰 수는 그대로 쓴다."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VT = HERE.parent / "vla_teacher"
sys.path.insert(0, str(VT))
REPO = HERE.parents[1]

MERGED = {   # 2B 병합 교사(teacher_meta.json 의 pixels·system 만 읽는다)
    "nusc": REPO / "results/vla_teacher/merged_foldA_qa",
    "navsim": REPO / "results/vla_teacher/navsim_merged_foldA_qa",
    "b2d": REPO / "results/vla_teacher/b2d/b2d_merged_foldA_qa",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(MERGED))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    meta = json.load(open(MERGED[a.dataset] / "teacher_meta.json"))
    if a.dataset == "b2d":
        import extract_teacher_cache_b2d as E
        from sft_common import build_messages, build_user_text, cam_paths, system_text, load_fold_split  # noqa: F401
        import b2d_sft_common as BS
        items, _, _ = E.assigned("A", str(BS.B2D_FOLD_FILE))
        n_img, n_cams = E.N_IMG, BS.B2D_NUM_CAMS
    elif a.dataset == "navsim":
        import extract_teacher_cache_navsim as E
        import navsim_sft_common as NS
        import laq_cache_layout_navsim as LN
        from sft_common import build_messages, build_user_text, cam_paths, system_text
        _, items, _, _, _ = E.scan_assignment(NS.NAVSIM_GT_DIR, NS.NAVSIM_FOLD_FILE, need_records_for="A")
        n_img, n_cams = E.N_IMG, LN.NUM_CAMS
    else:
        import extract_teacher_cache_v2 as E
        from sft_common import FOLD_FILE, build_messages, build_user_text, cam_paths, system_text
        data_dir = REPO / "data/vla_teacher/v2"   # teacher_meta 의 data_dir 은 옛 /workspace 경로(이 서버에 없음)
        items, _, _ = E.assigned_records(str(data_dir), FOLD_FILE, "A")
        items = [(p, E.strip_gt(r)) for p, r in items]
        n_img, n_cams = 12, 6
    # 앞쪽이 아니라 배정 목록 전체에서 고르게 n 개(장면 다양성)
    step = max(1, len(items) // a.n)
    pick = [items[i][1] for i in range(0, step * a.n, step)][:a.n]
    recs = []
    for r in pick:
        sysm = system_text(r, meta["system"])
        msgs = build_messages(sysm, build_user_text(r), n_img)
        paths = [str(p) for p in cam_paths(r, True, "prev_first", n_cams)]
        recs.append(dict(token=r["token"], messages=msgs, user_text=build_user_text(r), images=paths))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = dict(dataset=a.dataset, pixels=meta["pixels"], system=meta["system"], n_img=n_img, n_assigned=len(items), records=recs,
               answer_tokens={"nusc": 547, "navsim": 549, "b2d": 547}[a.dataset])
    p = out / f"prompts_{a.dataset}.json"
    json.dump(doc, open(p, "w"), ensure_ascii=False, indent=1)
    print(f"[ok] {p} 표본 {len(recs)} / 배정 {len(items)}, 영상 {n_img}/표본, pixels {meta['pixels']}", flush=True)


if __name__ == "__main__":
    main()
