# 수정(2026-12-01): 사용자 지시 "교사 SFT 파일럿(1 프레임 vs 4 프레임 + 섞은 프레임)" — 새 파일(CPU). 학습·생성 행 jsonl.
"""출력 results/teacher_geom_accuracy_20261201/mf_data/
  train_4F.jsonl / train_1F.jsonl : sets.json 의 train(= train.A − holdout.A, stride 4) × 6 캠. 정답은 두 갈래 같은 문자열(입력만 다름).
  eval_4F.jsonl / eval_1F.jsonl   : E × 6 캠(정답 없음 — answer 키 자체가 없다).
  eval_4F_shuf.jsonl              : E × 6 캠, 현재 영상은 그대로·이전 3 장은 다른 장면 표본(같은 캠, 이전 3 키프레임 모두 있는 E 표본)의
                                    이전 3 장으로 바꿈. 유효성 표시는 'available' 3 개(실제 4F 와 같은 모양). 짝 규칙: E 를 sha1 순으로 놓고
                                    i → (i + n//2 + s) mod n 중 장면이 다르고 이전 3 장이 모두 있는 첫 표본(s = 0, 1, ...).
  stats.json : 행 수, 정답 토큰 길이(문자 수 근사 아님 — 토크나이저), 생성 상한 = train 정답 최대 토큰 × 1.3, 장면 시작부 행 수.
행 = {token, scene, cam, imgs, avail, prompt[, answer]}. imgs 순서 = [t−1.5, t−1.0, t−0.5, t] (1F 는 [t])."""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tga_common as G  # noqa: E402
import mf_format as M  # noqa: E402

OUT = os.path.join(G.OUT, "mf_data")


def rows_for(tok, chain, with_answer, shuf_chain=None):
    ch = chain[tok]; info = ch[0]
    r4, r1 = [], []
    for cam in M.CAMS:
        imgs, avail = M.frame_images(ch, cam)
        base = dict(token=tok, scene=info["scene_token"], cam=cam)
        a4 = dict(base, imgs=imgs, avail=avail, prompt=M.build_prompt(cam, info, avail))
        a1 = dict(base, imgs=[imgs[-1]], avail=[True], prompt=M.build_prompt(cam, info, n_frames=1))
        if shuf_chain is not None:
            dimgs, davail = M.frame_images(shuf_chain, cam)
            assert all(davail)
            a4 = dict(base, imgs=dimgs[:3] + [imgs[-1]], avail=[True] * 4, prompt=M.build_prompt(cam, info, [True] * 4),
                      shuf_donor=shuf_chain[0]["token"])
        if with_answer:
            ans = M.format_answer(M.gt_objects(ch, cam))
            a4["answer"] = ans; a1["answer"] = ans
        r4.append(a4); r1.append(a1)
    return r4, r1


def main():
    os.makedirs(OUT, exist_ok=True)
    infos = G.load_infos(); chain = G.prev_chain(infos)
    sets = G.load_sets()
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.join(G.ROOT, "tools/vla_teacher"))
    from sft_common import BASE_QWEN
    tok = AutoTokenizer.from_pretrained(BASE_QWEN)
    stats = {}
    # 학습
    t4, t1 = [], []
    for t in sets["train"]:
        a, b = rows_for(t, chain, True); t4 += a; t1 += b
    L = np.array([len(tok(r["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]) for r in t4])
    stats["train"] = dict(rows=len(t4), samples=len(sets["train"]), ans_tok_mean=float(L.mean()), ans_tok_p99=float(np.percentile(L, 99)),
                          ans_tok_max=int(L.max()), rows_with_missing_prev=int(sum(not all(r["avail"]) for r in t4)),
                          n_obj=int(sum(int(r["answer"].split("\n")[0][2:]) for r in t4)))
    stats["max_new_tokens"] = int(np.ceil(L.max() * 1.3))
    # 평가
    E = sets["E"]
    e4, e1 = [], []
    for t in E:
        a, b = rows_for(t, chain, False); e4 += a; e1 += b
    n = len(E); full = [chain[t][3] is not None for t in E]
    es, donors = [], {}
    for i, t in enumerate(E):
        for s in range(n):
            j = (i + n // 2 + s) % n
            if full[j] and chain[E[j]][0]["scene_token"] != chain[t][0]["scene_token"]:
                donors[t] = E[j]; break
        a, _ = rows_for(t, chain, False, shuf_chain=chain[donors[t]]); es += a
    stats["eval"] = dict(rows=len(e4), samples=n, rows_with_missing_prev=int(sum(not all(r["avail"]) for r in e4)),
                         shuf_same_scene=int(sum(chain[d][0]["scene_token"] == chain[t][0]["scene_token"] for t, d in donors.items())))
    for name, rows in (("train_4F", t4), ("train_1F", t1), ("eval_4F", e4), ("eval_1F", e1), ("eval_4F_shuf", es)):
        p = os.path.join(OUT, f"{name}.jsonl")
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        stats[f"sha256_{name}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if any("answer" in r for r in e4 + e1 + es):
        raise RuntimeError("평가 행에 정답이 들어감")
    stats["format"] = M.FORMAT; stats["pixels"] = M.PIXELS
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
