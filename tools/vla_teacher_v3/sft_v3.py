# 수정(2026-12-01): 교사 재생성 v3 — SFT 진입점(train_sft.py 를 그대로 쓰고 v3 자료 경로만 끼운다. v2 파일 무수정).
"""v3 교사 SFT = v2 train_sft.py 학습 루프 그대로 + 행 두 종류(Q1 main, Q2 far).

끼우는 것(런타임 치환, 원본 파일 수정 없음):
  * train_sft.select_train_holdout → v2 와 같은 fold 규칙으로 Q1 행(표본당 1, v2 fold_split.json 해시 검사 통과)을 고른 뒤,
    같은 표본의 Q2 행(teacher_far_train.jsonl)을 학습·hold-out 각각에 붙인다(표본 단위로 같은 쪽 — 누설 없음).
  * train_sft.TeacherSFTDataset → V3Dataset: Q2 행은 영상 24 장(이전 12 + 현재 12 띠 조각, crop_v3 고정 규칙)으로 채팅 틀을 만든다.
  * sft_common.answer_line_roles: Q2 행은 의도·행동 줄이 없으니 전부 'other'(Q1·v2 행은 원래 함수 그대로).
Q2 영상은 v2 와 같은 화소 예산(--pixels 기본 200·28·28)을 장마다 적용 → 띠가 원본 대비 ≈ 2.2 배 축척(2 조각).

사용(GPU, 사용자 승인 뒤 — scripts/vla_teacher_v3/run_v3_nusc_teacher.sh):
  python tools/vla_teacher_v3/sft_v3.py --fold A --data_dir data/vla_teacher/v3 --base <qa_full_foldA/best> \
      --max_answer_tokens 1100 --out results/vla_teacher_v3/sft_foldA [train_sft.py 의 나머지 인자 그대로]
  --dry_run 은 CPU 에서 표본 수·정답 길이·step 수만(모델 미적재).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import crop_v3 as CR  # noqa: E402
import sft_common as S  # noqa: E402

N_CUR = 6


def load_images_v3(rec, use_prev=True, order="prev_first", n_cams=N_CUR):
    """Q1·v2 행 = sft_common.load_images 그대로. Q2 행 = 이전(없으면 현재 반복) 6 캠 → 조각, 그다음 현재 6 캠 → 조각."""
    if rec.get("qtype") != "far":
        return _orig_load(rec, use_prev, order, n_cams)
    from PIL import Image
    if not use_prev or order != "prev_first":
        raise ValueError("Q2 행은 prev_first·이전 프레임 사용만 지원(설계 고정)")
    paths = S.cam_paths(rec, True, "prev_first", n_cams)      # 이전 6 + 현재 6, 없는 이전 = 생성기 cams_prev(현재 복제)
    c = rec["crops"]; nt = int(c["n_tiles"])
    out = []
    variant = c.get("variant", "real")             # 관문 대조(평가 때만): 'lowres' = v2 축척으로 줄였다 되돌린 영상에서 같은 띠
    if variant not in ("real", "lowres"):          #   (토큰 수 같음, 해상도 정보만 v2 수준) — 'shuffle' 은 레코드 교체로 만든다
        raise ValueError(variant)
    bw, bh = CR.smart_resize(CR.IMG_H, CR.IMG_W)[::-1]
    for fi, boxes in ((0, c["boxes_prev"]), (1, c["boxes_cur"])):
        if len(boxes) != n_cams * nt:
            raise ValueError(f"{rec['token']}: 조각 상자 {len(boxes)} != {n_cams * nt}")
        for ci in range(n_cams):
            img = Image.open(paths[fi * n_cams + ci]).convert("RGB")
            if variant == "lowres":
                img = img.resize((bw, bh), Image.BICUBIC).resize(img.size, Image.BICUBIC)
            for k in range(nt):
                out.append(CR.crop_image(img, boxes[ci * nt + k]))
    return out


def n_images(rec, use_prev):
    if rec.get("qtype") == "far":
        return 2 * N_CUR * int(rec["crops"]["n_tiles"])
    return N_CUR * (2 if use_prev else 1)


class V3Dataset(S.TeacherSFTDataset):
    def prompt(self, rec, drop_cmd=False, drop_ego=False):
        user = S.build_user_text(rec, drop_cmd, drop_ego)
        msgs = S.build_messages(S.system_text(rec, self.system_mode), user, n_images(rec, self.use_prev))
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def __getitem__(self, i):
        old, old_r = S.load_images, S.answer_line_roles
        S.load_images = load_images_v3                # __getitem__ 안 영상 적재·줄 역할만 v3 판(행 종류로 분기)
        S.answer_line_roles = answer_line_roles_v3
        try:
            return super().__getitem__(i)
        finally:
            S.load_images, S.answer_line_roles = old, old_r


_orig_roles = S.answer_line_roles
_orig_load = S.load_images


def answer_line_roles_v3(rec):
    if rec.get("qtype") == "far":
        return [(0, len(rec["answer"]), "other")]
    return _orig_roles(rec)


def far_rows(data_dir, split):
    p = os.path.join(str(data_dir), f"teacher_far_{split}.jsonl")
    d = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            if r["token"] in d:
                raise ValueError(f"Q2 행 중복 {r['token']}")
            d[r["token"]] = r
    return d


# ---------------------------------------------------------------- 따뜻한 시작(v2 병합 교사 → v3 LoRA)
# 근거(설계 §3.1): nuScenes 공개 QA 학습 체크포인트(results/vla_teacher/qa_full_fold{A,B})와 QA 자료(data/nuscenes_qa)가
#   이 서버에 없다(12-01 확인) → v2 와 같은 'QA → SFT' 를 다시 하려면 QA 자료 재다운로드(사용자 승인)가 필요하다.
#   기본안 = 같은 fold 의 v2 병합 교사(merged_fold{A,B}_qa)에서 시작. fold 는 그대로(교사 A 는 train.A 만 봄) → 교차 적합 유지.
#   base_chain 에 kind='v2_teacher_merged' 로 출처(교사 meta sha256·v2 의 QA 사슬 기록)를 남기고, 같은 fold·분할 해시·특수토큰을 검사한다.
WARM = dict(on=False)


def base_chain_info_v3(base, fold, fold_file=S.FOLD_FILE):
    from pathlib import Path
    tm = Path(base) / "teacher_meta.json"
    if (Path(base) / S.QA_META).exists() or not tm.exists():
        return _orig_bci(base, fold, fold_file)
    m = json.load(open(tm))
    if not m.get("merged_from"):
        raise SystemExit(f"[거부] {tm}: 병합 교사가 아니다(merged_from 없음) — v3 따뜻한 시작은 병합 v2 교사만")
    fi = m.get("fold") or {}
    d, _ = S.load_fold_split(fold_file)
    if fi.get("fold") != fold or fi.get("fold_sha256") != d["sha256"]:
        raise SystemExit(f"[거부] v2 교사 fold={fi.get('fold')}·분할 해시가 이번 fold {fold}·현재 분할과 다르다(교차 적합 깨짐)")
    import common_v3 as C3
    if m.get("special_tokens") != C3.SPECIAL_TOKENS:
        raise SystemExit("[거부] v2 교사 특수토큰 목록이 v3 와 다르다")
    return dict(kind="v2_teacher_merged", path=S._realpath(base), teacher_meta_sha256=S.file_sha256(tm), fold=fold,
                fold_sha256=d["sha256"], v2_base_chain=m.get("base_chain"), v2_merged_from=m.get("merged_from"))


def add_special_tokens_v3(tok, toks):
    vocab = tok.get_vocab()
    have = [t in vocab for t in toks]
    if not any(have):
        WARM["on"] = False
        return _orig_add(tok, toks)
    if not all(have):
        raise ValueError(f"특수토큰 일부만 있음({sum(have)}/{len(toks)}) — 출처가 다른 토크나이저")
    ids = tok.convert_tokens_to_ids(toks)
    if ids != list(range(ids[0], ids[0] + len(toks))):
        raise ValueError("기존 특수토큰 id 가 연속·같은 순서가 아니다")
    WARM["on"] = True
    return ids, ids[0]


def init_new_rows_v3(model, tok, toks, new_ids, n_base, mode="desc", seed=0):
    if not WARM["on"]:
        return _orig_init(model, tok, toks, new_ids, n_base, mode=mode, seed=seed)
    import torch
    W = model.get_input_embeddings().weight
    rows = W[new_ids].float()
    if not bool(torch.isfinite(rows).all()) or len(tok) > W.shape[0]:
        raise RuntimeError("따뜻한 시작: v2 교사 토큰 행이 비유한이거나 어휘가 임베딩보다 크다")
    print(f"[v3] 따뜻한 시작: v2 교사의 학습된 토큰 행 {len(new_ids)} 개를 그대로 쓴다(재초기화 안 함)", flush=True)


_orig_bci, _orig_add, _orig_init = S.base_chain_info, S.add_special_tokens, S.init_new_rows


def install_chain():
    """추출·병합 단계에서도 같은 base 규칙(verify_teacher_chain 이 S.base_chain_info 를 부른다)."""
    S.base_chain_info = base_chain_info_v3


def install(data_dir_hint=None):
    import train_sft as TS
    S.answer_line_roles = answer_line_roles_v3
    install_chain()
    TS.base_chain_info = base_chain_info_v3
    TS.add_special_tokens = add_special_tokens_v3
    TS.init_new_rows = init_new_rows_v3
    TS.TeacherSFTDataset = V3Dataset
    orig = TS.select_train_holdout

    def select_v3(args, recs, nav_sel=None):
        if nav_sel is not None:
            raise SystemExit("v3 SFT 는 nuScenes 전용(NAVSIM·B2D 는 설계 §5 의 별도 단계)")
        tr, ho, hold, hold_hash, hold_path, finfo = orig(args, recs, nav_sel)
        far = far_rows(S.resolve_data_dir(args.data_dir), "train")
        miss = [r["token"] for r in tr + ho if r["token"] not in far]
        if miss:
            raise SystemExit(f"Q2 행 없는 표본 {len(miss)} (예 {miss[:3]}) — gen_teacher_gt_v3 를 같은 표본으로 다시")
        for r in tr + ho:
            if r.get("qtype") != "main":
                raise SystemExit(f"{r['token']}: Q1 파일에 qtype=main 아닌 행")
        tr2 = tr + [far[r["token"]] for r in tr]
        ho2 = ho + [far[r["token"]] for r in ho]
        print(f"[v3] Q1 {len(tr)} + Q2 {len(tr)} = 학습 {len(tr2)} 행 / hold-out {len(ho2)} 행", flush=True)
        return tr2, ho2, hold, hold_hash, hold_path, finfo
    TS.select_train_holdout = select_v3
    return TS


def contact_sheet(recs, by_token, path):
    """검사 그림: 표본마다 현재 프레임 6 캠 띠(2 조각을 다시 이어 붙임) + 먼 GT(20–55 m) 투영 상자(라벨 확인용 — 추론 입력 아님)."""
    from PIL import Image, ImageDraw
    import numpy as np
    rows = []
    for r in recs:
        info = by_token[r["token"]]
        ims = load_images_v3(r)
        nt = int(r["crops"]["n_tiles"]); cur = ims[N_CUR * nt:]
        strips = []
        for ci, cam in enumerate(CR.QWEN_CAMS):
            top, bot = r["crops"]["bands_cur"][ci]
            full = Image.new("RGB", (CR.IMG_W, bot - top))
            for k in range(nt):
                l, t, rr, b = r["crops"]["boxes_cur"][ci * nt + k]
                full.paste(cur[ci * nt + k], (l, 0))
            dr = ImageDraw.Draw(full)
            for o in r["targets"]["far_objects"]:
                p = CR.project_box(info["cams"][cam], CR.box_corners_lidar(np.asarray(info["gt_boxes"])[o["box_index"]]))
                if p is None or not (0 <= 0.5 * (p[0] + p[2]) < CR.IMG_W):
                    continue
                dr.rectangle([p[0], p[1] - top, p[2], p[3] - top], outline=(255, 0, 0), width=3)
            strips.append(full.resize((CR.IMG_W // 4, (bot - top) // 4)))
        h = max(s.size[1] for s in strips)
        row = Image.new("RGB", (CR.IMG_W // 4 * 6, h))
        for k, s in enumerate(strips):
            row.paste(s, (k * CR.IMG_W // 4, 0))
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].size[0], sum(r.size[1] for r in rows)))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.size[1]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sheet.save(path)


if __name__ == "__main__":
    TS = install()
    TS.main()
