# 수정(2026-11-18): 새 파일 — 교사 캐시 "샤드 끝 짧은 배치" 원인 확인.
#   캐시 추출(extract_teacher_cache_b2d.py, batch 16, 샤드 2 개, 재개 없음)에서 샤드 표본 수가 16 의 배수가 아니면 마지막 배치는 16 행보다
#   짧다(교사 B: 샤드 0 = 12,485 = 780×16 + 5, 샤드 1 = 12,484 = 780×16 + 4; 교사 A 는 12,480 = 780×16 로 나머지 0).
#   그 표본들의 캐시는 배치 5/4 커널로 만들어졌으므로 배치 16(복제 배치·서버)과 다를 수 있다. 이 시험은 색인 파일 끝 n%16 표본을
#   원래 순서·원래 배치 크기(pad_mode="none")로 다시 돌려 캐시와 비트 동일한지(=원인 확정), 같은 표본을 배치 16(서버 기본)으로
#   돌렸을 때 캐시와의 차이를 기록한다.
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import torch  # noqa: E402
import laq_teacher_builder_b2d as TB  # noqa: E402
import laq_teacher_server_b2d_20261118 as SV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="B", choices=["A", "B"])
ap.add_argument("--cache_root", default=os.path.join(REPO, "data", "bench2drive", "laq_cache"))
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(4)
T = SV.BatchedTeacherB2D(os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa"), a.fold, device="cuda",
                         cache_root=a.cache_root)
E = TB._mods()
S = sys.modules["sft_common"]
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
recs = {r["token"]: (p, r) for p, r in items}
res = dict(fold=a.fold, shards=[])
for f in sorted(E.index_files(__import__("pathlib").Path(a.cache_root), a.fold)):
    lines = [json.loads(x) for x in open(f)]
    tail = len(lines) % T.gen_batch
    ent = dict(index=os.path.basename(f), n=len(lines), tail=tail, rows=[])
    if tail:
        toks = [e["token"] for e in lines[-tail:]]
        rows = [(S.load_images(recs[t][1], True, "prev_first", 6), S.build_user_text(recs[t][1])) for t in toks]
        for mode in ("none", "replica"):
            out, binfo = T.infer_batch(rows, pad_mode=mode, return_folders=True)
            for t, o, e in zip(toks, out, lines[-tail:]):
                c = {k: torch.load(os.path.join(a.cache_root, k, f"{t}.pt"), map_location="cpu", weights_only=True)["hidden"]
                     for k in TB.TEACHER_CACHE_FOLDERS}
                tok_same = sum(int(x == y) for x, y in zip(o["teacher_info"]["gen_ids"], e["gen_ids"]))
                eq = tok_same == len(e["gen_ids"]) and all(torch.equal(o["folders"][k], c[k]) for k in c)
                mx = max(float((o["folders"][k].float() - c[k].float()).abs().max()) for k in c)
                ent["rows"].append(dict(mode=mode, batch=binfo["G"], token=t, part=recs[t][0], tok_same=tok_same, bit_equal=eq,
                                        max_abs=round(mx, 5)))
                print(json.dumps(ent["rows"][-1], ensure_ascii=False), flush=True)
            if mode == "replica":
                rep_out = out
        # 지금 에이전트 경로(같은 표본 16 복제) == 서버 경로(배치 16, 행 0 복제 채움)인지: 샤드 끝 첫 표본으로 직접 비교
        o = T.infer(*rows[0], return_folders=True)
        same = o["teacher_info"]["gen_ids"] == rep_out[0]["teacher_info"]["gen_ids"] and torch.equal(o["qwen_hidden"], rep_out[0]["qwen_hidden"])
        ent["replicated_path_eq_server_row0"] = dict(token=toks[0], equal=bool(same))
        print(json.dumps(ent["replicated_path_eq_server_row0"], ensure_ascii=False), flush=True)
    res["shards"].append(ent)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
ok = all(r["bit_equal"] for s in res["shards"] for r in s["rows"] if r["mode"] == "none")
print(("PASS" if ok else "FAIL") + ": 샤드 끝 짧은 배치를 원래 배치 크기로 다시 돌리면 캐시와 비트 동일", flush=True)
