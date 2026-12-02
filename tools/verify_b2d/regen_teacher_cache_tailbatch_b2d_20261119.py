# 수정(2026-11-19): 새 파일 — 교사 B 캐시 "샤드 끝 짧은 배치"(배치 5·4 로 생성된 val.A 9 표본)를 배치 16 으로 다시 만들어
#   원본 캐시를 건드리지 않고 별도 overlay 폴더에 같은 형식(<folder>/<clip>/<kf:05d>.pt = {'hidden': (L,D) bf16, 'attn_mask': (L,) uint8},
#   색인 jsonl 줄 형식도 같음)으로 쓴다. 배치 16 계산은 교사 서버 코드(laq_teacher_server_b2d_20261118.BatchedTeacherB2D.infer_batch,
#   pad_mode="replica" = 실제 행 뒤에 행 0 복제로 16 행 채움, 수정 없이 import)를 그대로 쓴다.
#   검증: (a) 새 값 == 지금 에이전트 경로(OnlineTeacherB2D.infer, 같은 표본 16 복제) 비트 동일, 그리고 == 다른 구성의 서버 배치
#             (9 표본 한 배치 + 행 0 복제 7) 비트 동일,
#         (b) 원래 배치 크기 5/4(pad_mode="none")로 다시 돌리면 기존 캐시와 비트 동일(+ 색인 줄의 지표까지 재현),
#         (c) 형식: 원본 .pt 를 같은 저장 함수로 다시 저장하면 바이트 동일(=저장 형식 동일) — 새 파일도 같은 함수로 저장.
#   색인 줄의 fwd_gen_agree·unconstrained_agree·would_end_after 는 캐시 생성기와 같은 계산(lm_head(마지막 은닉) → 문법 안 argmax 일치율)으로
#   만든다. 서버 코드가 S.lm_forward 를 모듈 속성으로 부르므로, 출력만 보관하는 감싸기 함수로 바꿔 끼운다(계산은 그대로).
import argparse
import datetime
import hashlib
import io
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
import torch  # noqa: E402
import laq_teacher_builder_b2d as TB  # noqa: E402
import laq_teacher_server_b2d_20261118 as SV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="B", choices=["B"])
ap.add_argument("--cache_root", default=os.path.join(REPO, "data", "bench2drive", "laq_cache"))
ap.add_argument("--out_root", default=os.path.join(REPO, "results", "b2d_teacher_cache_fix_20261119", "foldB_tailfix"))
ap.add_argument("--no_warmup", action="store_true")
a = ap.parse_args()
torch.set_num_threads(4)
cache_root = os.path.realpath(a.cache_root)
out_root = os.path.realpath(a.out_root)
if out_root.startswith(cache_root + os.sep) or out_root == cache_root:
    raise SystemExit("[거부] overlay 출력이 원본 캐시 안이다")
if os.path.exists(os.path.join(out_root, "manifest.json")):
    raise SystemExit(f"[거부] 이미 결과가 있다: {out_root}")

T = SV.BatchedTeacherB2D(os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa"), a.fold, device="cuda",
                         cache_root=cache_root)
E = TB._mods()
S = sys.modules["sft_common"]
FOLDERS = list(TB.TEACHER_CACHE_FOLDERS)
assert sorted(FOLDERS) == sorted(E.LY.FOLDERS), (FOLDERS, E.LY.FOLDERS)

# ---- lm_forward 출력 보관(계산 불변)
_orig_lm_forward = S.lm_forward
_cap = []


def _lm_forward_keep(model, batch, rope):
    o = _orig_lm_forward(model, batch, rope)
    _cap.append(o.last_hidden_state.detach())
    return o


S.lm_forward = _lm_forward_keep


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def save_bytes(obj):
    b = io.BytesIO()
    torch.save(obj, b)
    return b.getvalue()


def index_metrics(last_rows, gen, P):
    """extract_teacher_cache_b2d.run 과 같은 계산: 순전파 ↔ 생성 일치(제약 안 argmax) · 547 뒤 종료 예측."""
    ans_n = E.LY.ANSWER_TOKENS
    m = []
    for last, g in zip(last_rows, gen):
        with torch.no_grad():
            lg = T.model.lm_head(last[P - 1:P - 1 + ans_n + 1])
            am_ = lg.argmax(-1)
            gi, gv = T.grammar.gather_index(T.grammar.replay_keys(g.tolist()), lg.device)
            amc = gi.gather(1, lg[:ans_n].gather(1, gi).masked_fill(~gv, float("-inf")).argmax(-1, keepdim=True))[:, 0]
        m.append(dict(fwd_gen_agree=round(float((amc == g).float().mean()), 5),
                      unconstrained_agree=round(float((am_[:ans_n] == g).float().mean()), 5),
                      would_end_after=int(am_[-1]) in (T.IMEND, T.EOT)))
    return m


def run_batch(rows, mode):
    """서버 infer_batch 실행 + 실제 행의 마지막 은닉(색인 지표용)."""
    _cap.clear()
    out, binfo = T.infer_batch(rows, pad_mode=mode, return_folders=True)
    F = T.fwd_batch
    last = [_cap[i // F][i % F] for i in range(len(rows))]
    P = binfo["P"]
    gen = [torch.tensor(o["teacher_info"]["gen_ids"], device=last[0].device) for o in out]
    return out, binfo, index_metrics(last, gen, P)


def same_out(x, y):
    return (x["teacher_info"]["gen_ids"] == y["teacher_info"]["gen_ids"]
            and all(torch.equal(x[k].cpu(), y[k].cpu()) for k in ("qwen_hidden", "qwen_mask", "qwen_type"))
            and all(torch.equal(x["folders"][k], y["folders"][k]) for k in FOLDERS))


items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
recs = {r["token"]: (p, r) for p, r in items}
idx_files = sorted(E.index_files(__import__("pathlib").Path(cache_root), a.fold))
groups = []
for f in idx_files:
    lines = [json.loads(x) for x in open(f)]
    tail = len(lines) % T.gen_batch
    if tail:
        groups.append(dict(index=os.path.basename(f), n=len(lines), tail=tail, entries=lines[-tail:]))
print(f"[tailfix] 짧은 배치 묶음: {[(g['index'], g['n'], g['tail']) for g in groups]}", flush=True)
assert sum(g["tail"] for g in groups) == 9, "예상 9 표본"

warm = None
if not a.no_warmup:
    warm = T.warmup()   # 서버와 같은 순서(예열 뒤 요청)
    print(f"[tailfix] warmup {warm}", flush=True)

res = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), fold=a.fold, cache_root=cache_root, out_root=out_root,
           warmup=warm, groups=[], samples=[])
new_out, new_metric, all_rows, all_toks = {}, {}, [], []
ok = True
for g in groups:
    toks = [e["token"] for e in g["entries"]]
    rows = [(S.load_images(recs[t][1], True, "prev_first", 6), S.build_user_text(recs[t][1])) for t in toks]
    all_rows += rows; all_toks += toks
    # (b) 원래 배치 크기로 → 기존 캐시와 비트 동일 + 색인 지표 재현
    out_n, bi_n, met_n = run_batch(rows, "none")
    gres = dict(index=g["index"], n=g["n"], tail=g["tail"], tokens=toks, binfo_none=bi_n)
    for t, o, m, e in zip(toks, out_n, met_n, g["entries"]):
        c = {k: torch.load(os.path.join(cache_root, k, f"{t}.pt"), map_location="cpu", weights_only=True)["hidden"] for k in FOLDERS}
        eq = o["teacher_info"]["gen_ids"] == e["gen_ids"] and all(torch.equal(o["folders"][k], c[k]) for k in FOLDERS)
        info = E.analyse_answer(T.tok, o["teacher_info"]["gen_ids"], T.template, T.grammar)
        idx_eq = all(info[k] == e[k] for k in info) and all(m[k] == e[k] for k in m)
        print(json.dumps(dict(check="b_orig_batch_reproduces_cache", token=t, bit_equal=eq, index_fields_equal=idx_eq)), flush=True)
        gres.setdefault("b_orig_batch", []).append(dict(token=t, bit_equal=eq, index_fields_equal=idx_eq))
        ok &= eq and idx_eq
    # 새 값: 서버 경로(배치 16, 행 0 복제 채움)
    out_r, bi_r, met_r = run_batch(rows, "replica")
    gres["binfo_replica"] = bi_r
    for t, o, m in zip(toks, out_r, met_r):
        new_out[t], new_metric[t] = o, m
    res["groups"].append(gres)

# (a1) 다른 구성의 서버 배치: 9 표본 한 배치 + 행 0 복제 7 행
out_9, bi_9, met_9 = run_batch(all_rows, "replica")
res["binfo_mixed9"] = bi_9
# (a2) 지금 에이전트 경로(같은 표본 16 복제, 행 0)
for t, row, o9, m9 in zip(all_toks, all_rows, out_9, met_9):
    oa = T.infer(*row, return_folders=True)
    e_agent = same_out(new_out[t], oa)
    e_mix = same_out(new_out[t], o9) and new_metric[t] == m9
    print(json.dumps(dict(check="a_new_eq_agent_and_mixed_server", token=t, eq_agent=e_agent, eq_mixed9=e_mix)), flush=True)
    res["samples"].append(dict(token=t, a_eq_agent_replica16=e_agent, a_eq_server_mixed9=e_mix))
    ok &= e_agent and e_mix

# (c) 형식 확인 + overlay 쓰기
X = E.X
orig_index = {e["token"]: e for g in groups for e in g["entries"]}
os.makedirs(os.path.join(out_root, "_index"), exist_ok=True)
idx_lines = []
fmt_ok = True
for s in res["samples"]:
    t = s["token"]
    o, m, e0 = new_out[t], new_metric[t], orig_index[t]
    p0, r = recs[t]
    e = dict(token=t, teacher=a.fold, part=p0, scene_token=r["scene_token"], frame_idx=r["frame_idx"], shard=e0["shard"])
    e.update(E.analyse_answer(T.tok, o["teacher_info"]["gen_ids"], T.template, T.grammar))
    e.update(m)
    e["gen_ids"] = o["teacher_info"]["gen_ids"]
    if list(e.keys()) != list(e0.keys()):
        raise RuntimeError(f"색인 줄 키 순서 불일치 {list(e.keys())} vs {list(e0.keys())}")
    if not e["layout_ok"]:
        raise RuntimeError(f"{t}: layout_bad")
    idx_lines.append(e)
    s.update(tok_same=sum(int(x == y) for x, y in zip(e["gen_ids"], e0["gen_ids"])), files={})
    for k in FOLDERS:
        src = os.path.join(cache_root, k, f"{t}.pt")
        d0 = torch.load(src, map_location="cpu", weights_only=True)
        if save_bytes(d0) != open(src, "rb").read():   # 같은 저장 함수로 원본을 다시 저장하면 바이트 동일해야 형식이 같다
            fmt_ok = False
        h = o["folders"][k].to("cpu", torch.bfloat16).contiguous()
        if tuple(h.shape) != tuple(d0["hidden"].shape) or h.dtype != d0["hidden"].dtype:
            raise RuntimeError(f"{t} {k}: 모양 {tuple(h.shape)} vs {tuple(d0['hidden'].shape)}")
        obj = {"hidden": h, "attn_mask": torch.ones(h.shape[0], dtype=torch.uint8)}
        if not torch.equal(obj["attn_mask"], d0["attn_mask"]):
            raise RuntimeError(f"{t} {k}: attn_mask 다름")
        dst = __import__("pathlib").Path(out_root) / k / f"{t}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        X.atomic_torch_save(obj, dst)
        rl = torch.load(dst, map_location="cpu", weights_only=True)
        assert torch.equal(rl["hidden"], h) and torch.equal(rl["attn_mask"], obj["attn_mask"])
        assert X.check_file(dst, h.shape[0], h.shape[1], deep=True) is None, X.check_file(dst, h.shape[0], h.shape[1], deep=True)
        s["files"][k] = dict(sha256_old=sha_file(src), sha256_new=sha_file(str(dst)),
                             max_abs_diff=float((h.float() - d0["hidden"].float()).abs().max()),
                             mean_abs_diff=float((h.float() - d0["hidden"].float()).abs().mean()))
    s["max_abs_diff"] = max(v["max_abs_diff"] for v in s["files"].values())
    print(json.dumps(dict(token=t, tok_same=s["tok_same"], max_abs_diff=s["max_abs_diff"],
                          per_folder={k: round(v["max_abs_diff"], 4) for k, v in s["files"].items()})), flush=True)
with open(os.path.join(out_root, "_index", "teacher_B.tailfix.jsonl"), "w") as f:
    for e in idx_lines:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
res["format_resave_bytes_equal"] = fmt_ok
res["all_checks_pass"] = bool(ok and fmt_ok)
res["method"] = ("BatchedTeacherB2D.infer_batch(rows, pad_mode='replica') per original shard-tail group "
                 "(5 rows + 11 replicas of row 0; 4 rows + 12 replicas), gen 16 / fwd 4, after warmup()")
json.dump(res, open(os.path.join(out_root, "manifest.json"), "w"), indent=1, ensure_ascii=False)
print(("PASS" if res["all_checks_pass"] else "FAIL") + f": tailfix overlay {out_root}", flush=True)
