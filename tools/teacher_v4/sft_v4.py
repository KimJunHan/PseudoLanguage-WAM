# 수정(2026-12-03): 교사 v4 SFT 진입점 — 새 파일. v2 train_sft.py 학습 루프 그대로, 런타임 치환만(원본 무수정).
"""끼우는 것:
  * 영상 적재: 레코드 cams_past(오프셋별 6 캠, 시간 오름차순) + 현재 6 캠, 각 영상을 896×448 로 직접 bicubic resize(자르기 없음;
    BEVCar 시험 시 기하 — nuscenes_data.py:752–757·논문 §IV-A, 보간만 bicubic). 처리기 화소 = 448·896(smart_resize 무변경, 512 토큰/장).
  * 영상 수 = 6 × (오프셋 수 + 1).
  * 따뜻한 시작·특수토큰 = v3 의 v2 병합 교사 출발 규칙(tools/vla_teacher_v3/sft_v3.py 함수 재사용; fold·분할 해시·특수토큰 검사).
  * 줄 역할: 새 줄(More/Range/Track)은 'other'(answer_spans 의 intent/action 문자 구간은 v2 와 같음).
사용(GPU): python tools/teacher_v4/sft_v4.py --fold A --data_dir data/vla_teacher/v4 --base results/vla_teacher/merged_foldA_qa \
           --pixels 401408 --max_answer_tokens 1400 --batch 1 --accum 16 --system data --prev on --out <dir> [train_sft 인자]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher_v3"))
import sft_common as S  # noqa: E402
import sft_v3 as S3  # noqa: E402

IMG_W, IMG_H = 896, 448
PIXELS = IMG_W * IMG_H
CAM_N = 6


def load_images_v4(rec, use_prev=True, order="prev_first", n_cams=CAM_N):
    from PIL import Image
    if order != "prev_first" or not use_prev:
        raise ValueError("v4 는 prev_first·과거 프레임 사용만(설계 고정)")
    paths = [p for fr in rec["cams_past"] for p in fr] + list(rec["cams"])
    if len(paths) != n_cams * (len(rec["cams_past"]) + 1):
        raise ValueError(f"{rec['token']}: 영상 수 {len(paths)}")
    return [Image.open(os.path.join(ROOT, p)).convert("RGB").resize((IMG_W, IMG_H), Image.BICUBIC) for p in paths]


class V4Dataset(S.TeacherSFTDataset):
    def prompt(self, rec, drop_cmd=False, drop_ego=False):
        user = S.build_user_text(rec, drop_cmd, drop_ego)
        n = CAM_N * (len(rec["cams_past"]) + 1)
        msgs = S.build_messages(S.system_text(rec, self.system_mode), user, n)
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def __getitem__(self, i):
        old = S.load_images
        S.load_images = load_images_v4
        try:
            return super().__getitem__(i)
        finally:
            S.load_images = old


def install():
    import train_sft as TS
    S3.install_chain()
    TS.base_chain_info = S3.base_chain_info_v3
    TS.add_special_tokens = S3.add_special_tokens_v3
    TS.init_new_rows = S3.init_new_rows_v3
    TS.TeacherSFTDataset = V4Dataset

    def resolve_v4(args):   # 화소 = 448·896(v4 고정), 6 캠. NAVSIM 은 v4 NAVSIM 생성기 뒤 별도 진입(설계 §4)
        if args.navsim_sft_dir is not None:
            raise SystemExit("v4 SFT 는 지금 nuScenes 만")
        if args.pixels not in (None, PIXELS) or args.num_cams not in (None, CAM_N):
            raise SystemExit(f"v4 는 pixels={PIXELS}·6 캠 고정")
        args.num_cams, args.pixels = CAM_N, PIXELS
    TS.resolve_navsim_args = resolve_v4
    sub = os.environ.get("V4_TRAIN_SUBSET")
    if sub:   # 파일럿: fold 선택(전체 자료·분할 해시 검사)은 원 함수 그대로, 그 뒤 학습 행만 고정 목록으로 줄인다(hold-out 은 그대로)
        import json
        keep = set(json.load(open(sub))["tokens"])
        orig = TS.select_train_holdout

        def select_sub(args, recs, nav_sel=None):
            tr, ho, *rest = orig(args, recs, nav_sel)
            tr2 = [r for r in tr if r["token"] in keep]
            if len(tr2) != len(keep):
                raise SystemExit(f"부분집합 {len(keep)} 중 학습 쪽 표본 {len(tr2)} — 다른 fold 표본이 섞였거나 자료가 다르다")
            print(f"[v4] 파일럿 부분집합: 학습 {len(tr)} → {len(tr2)} 행(hold-out {len(ho)} 그대로)", flush=True)
            return (tr2, ho, *rest)
        TS.select_train_holdout = select_sub
    return TS


if __name__ == "__main__":
    TS = install()
    TS.main()
