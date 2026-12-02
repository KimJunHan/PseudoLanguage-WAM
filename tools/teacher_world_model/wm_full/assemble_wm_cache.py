# 수정(2026-11-26): 통합 본 교사 캐시 조립·검증(CPU) — 새 파일.
"""행별 물체 토큰(gen_wm_cache.py --stage_dir) → data/nuscenes/laq_cache_wm/wm_objects/<token>.pt + _meta.json + _index.jsonl,
v2 7 폴더·_index 는 ../laq_cache 로 심볼릭 링크. 검사(하나라도 어기면 예외, 건너뛰기 없음):
  (1) 전 표본(train + val 34,149) × 6 캠의 생성 기록·물체 토큰 파일이 정확히 하나씩 있다.
  (2) fold 규칙: 표본을 만든 교사 = fold_split assignment(teacher_A → train.B + val.B, teacher_B → train.A + val.A). 학습 장면과 겹치지 않음.
  (3) hidden 유한, 모양 (n_obj, 1536), 생성 jsonl 의 행과 토큰 파일이 같은 행.
  L = 전 표본 물체 토큰 합의 최댓값(자르지 않음). 패딩 = 0, attn_mask 0.
  (4) 검토 2 사전 등록(11-26, 생성 전): L ≤ L_CAP = 2 × train GT 표본당 물체 최댓값(A 102, B 136 → 272). 넘으면 예외(자르지 않음 — 원인 조사).
  (5) 행별 stage n_tokens == 생성 기록 n_new, lost_last == hit_max. hit_max 비율 ≤ 0.15, 형식 틀린 줄 비율 ≤ 0.05 이어야 launch_rule_pass.
--decision : 사전 등록 사용 규칙(§8.2) 판정 json 경로 — PASS 가 참이어야 _VERIFIED.json 을 PASS 로 쓴다(학생 체인 기동 조건).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
from sft_common import load_fold_split  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")   # 수정: pcg_common.CAMS 순서(스모크에서 assert 로 발견)
CACHE = Path("/home1/irteam/data-vol1/src/HiP-AD/data/nuscenes")
L_CAP = 272
HIT_MAX_CAP, BAD_LINE_CAP = 0.15, 0.05
V2_ITEMS = ("context", "detection", "tracking", "motion", "map", "plan", "action", "_index")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="gen_<T>.jsonl 이 있는 자료 폴더")
    ap.add_argument("--gen_name", default="gen", help="gen 또는 gen_WAdrop(파일 gen_<T>.jsonl / gen_<T>_WAdrop.jsonl)")
    ap.add_argument("--runs", nargs=2, required=True, help="교사 A, B 실행 폴더(그 안 gen/*.jsonl, stage/)")
    ap.add_argument("--fmt", choices=["v1", "v2"], required=True)
    ap.add_argument("--decision", required=True)
    ap.add_argument("--out_root", default=str(CACHE / "laq_cache_wm"))
    ap.add_argument("--max_samples", type=int, default=0, help="부분 캐시 스모크용(_VERIFIED 는 쓰지 않음)")
    a = ap.parse_args()
    import sys as _s
    sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_pilot")); sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
    import pcg_common as P1
    assert tuple(P1.CAMS) == CAMS, "캠 순서가 pcg_common 과 다르다"
    vf = Path(a.out_root) / "wm_objects" / "_VERIFIED.json"
    if vf.exists() and not a.max_samples:   # 검토 2: 이전 판정이 남아 학생 체인을 잘못 띄우지 않게
        os.remove(vf)
    d, _ = load_fold_split()
    gen_sc = {"A": set(d["train"]["B"]["scenes"]) | set(d["val"]["B"]["scenes"]), "B": set(d["train"]["A"]["scenes"]) | set(d["val"]["A"]["scenes"])}
    trn_sc = {"A": set(d["train"]["A"]["scenes"]), "B": set(d["train"]["B"]["scenes"])}
    per = {}   # token -> (teacher, scene, {cam: rec})
    for T, run in zip("AB", a.runs):
        sfx = "" if a.gen_name == "gen" else "_WAdrop"
        rows = [json.loads(l) for l in open(ROOT / a.data / f"gen_{T}{sfx}.jsonl")]
        recs = {}
        for f in sorted((ROOT / run / "gen").glob("*.jsonl")):
            for l in open(f):
                r = json.loads(l); k = (r["token"], r["cam"])
                if k in recs:
                    raise RuntimeError(f"교사 {T}: 생성 기록 중복 {k}")
                recs[k] = r
        for r in rows:
            if r["scene"] not in gen_sc[T] or r["scene"] in trn_sc[T]:
                raise RuntimeError(f"fold 규칙 위반: 교사 {T} 가 {r['scene']} 생성")
            k = (r["token"], r["cam"])
            if k not in recs and not a.max_samples:
                raise RuntimeError(f"교사 {T}: 생성 기록 없음 {k}")
            if r["token"] in per and per[r["token"]][0] != T:
                raise RuntimeError(f"{r['token']} 가 두 교사에 배정")
            per.setdefault(r["token"], [T, r["scene"], {}])
            if k in recs:
                per[r["token"]][2][r["cam"]] = recs[k]
    toks = sorted(per)
    if a.max_samples:
        toks = [t for t in toks if len(per[t][2]) == 6][:a.max_samples]
    elif len(toks) != 34149:
        raise RuntimeError(f"표본 {len(toks)} != 34,149")
    # 1 차: 개수만 읽어 L 결정
    n_tot = {}
    for t in toks:
        T, sc, cams = per[t]
        if len(cams) != 6:
            raise RuntimeError(f"{t}: 캠 {len(cams)}/6")
        s = 0
        for c in CAMS:
            x = torch.load(ROOT / a.runs["AB".index(T)] / "stage" / f"{t}__{c}.pt", map_location="cpu", weights_only=True)
            rc = cams[c]
            if x["n_tokens"] != rc["n_new"] or bool(x["lost_last"]) != bool(rc["hit_max"]):
                raise RuntimeError(f"{t}/{c}: stage n_tokens {x['n_tokens']} / lost_last {x['lost_last']} ≠ 기록 n_new {rc['n_new']} / hit_max {rc['hit_max']}")
            s += x["n_obj"]
        n_tot[t] = s
    L = max(max(n_tot.values()), 1)
    if L > L_CAP:
        raise RuntimeError(f"L {L} > 사전 등록 상한 {L_CAP} — 교사가 물체를 과다 생성, 원인 조사 필요")
    out = Path(a.out_root) / ("wm_objects" if not a.max_samples else "wm_objects_smoke")
    out.mkdir(parents=True, exist_ok=True)
    for it in V2_ITEMS:
        lk = Path(a.out_root) / it
        if lk.is_symlink() and not lk.exists():   # 검토 2: 깨진 링크
            raise RuntimeError(f"깨진 심볼릭 링크 {lk}")
        if not lk.exists():
            os.symlink(f"../laq_cache/{it}", lk)
    idx = open(out / "_index.jsonl.tmp", "w"); n_nonfinite = 0
    tot_cams = tot_hm = tot_lines = tot_bad = n_decl_mis = 0
    for t in toks:
        T, sc, cams = per[t]
        hs, nb, hm, ndm = [], 0, 0, 0
        for c in CAMS:
            x = torch.load(ROOT / a.runs["AB".index(T)] / "stage" / f"{t}__{c}.pt", map_location="cpu", weights_only=True)
            h = x["hidden"]
            if h.ndim != 2 or h.shape[0] != x["n_obj"] or (h.shape[0] and h.shape[1] != 1536):
                raise RuntimeError(f"{t}/{c}: 모양 {tuple(h.shape)} n_obj {x['n_obj']}")
            hs.append(h); nb += x["n_bad"]; hm += bool(cams[c]["hit_max"])
            if x.get("n_declared") is not None and x["n_declared"] != x["n_obj"]:
                ndm += 1
        H = torch.cat(hs) if hs else torch.zeros(0, 1536)
        if not torch.isfinite(H.float()).all():
            n_nonfinite += 1
            raise RuntimeError(f"{t}: 비유한 값")
        pad = torch.zeros(L, 1536, dtype=torch.bfloat16); pad[:H.shape[0]] = H.to(torch.bfloat16)
        m = torch.zeros(L, dtype=torch.uint8); m[:H.shape[0]] = 1
        p = out / f"{t}.pt"
        torch.save(dict(hidden=pad, attn_mask=m), str(p) + ".tmp"); os.replace(str(p) + ".tmp", p)
        idx.write(json.dumps(dict(token=t, teacher=T, scene=sc, n_objects=int(H.shape[0]), n_bad_lines=nb, hit_max_cams=hm, n_declared_mismatch_cams=ndm)) + "\n")
        tot_cams += 6; tot_hm += hm; tot_lines += int(H.shape[0]) + nb; tot_bad += nb; n_decl_mis += ndm
    idx.close(); os.replace(out / "_index.jsonl.tmp", out / "_index.jsonl")
    import numpy as np
    nv = np.array(list(n_tot.values()))
    meta = dict(folder="wm_objects", L=L, hidden_dim=1536, layer=18, format="pcgv2_wm" if a.fmt == "v2" else "w_v1", pool="line_mean_l18",
                teacher_chain_verified=True, n_samples=len(toks), n_obj_mean=float(nv.mean()), n_obj_p99=float(np.percentile(nv, 99)),
                n_obj_max=int(nv.max()), frac_zero=float((nv == 0).mean()), runs=a.runs, gen_name=a.gen_name)
    json.dump(meta, open(out / "_meta.json.tmp", "w"), indent=1); os.replace(out / "_meta.json.tmp", out / "_meta.json")
    dec = json.load(open(ROOT / a.decision))
    if not a.max_samples:
        hm_rate = tot_hm / max(tot_cams, 1); bad_rate = tot_bad / max(tot_lines, 1)
        ok = n_nonfinite == 0 and hm_rate <= HIT_MAX_CAP and bad_rate <= BAD_LINE_CAP and L <= L_CAP
        v = dict(PASS=bool(dec.get("PASS")) and ok, launch_rule_pass=bool(dec.get("PASS")), decision=dec, meta=meta,
                 checks=dict(all_present=True, fold_rule=True, finite=n_nonfinite == 0, hit_max_rate=hm_rate, hit_max_cap=HIT_MAX_CAP,
                             bad_line_rate=bad_rate, bad_line_cap=BAD_LINE_CAP, n_declared_mismatch_cams=n_decl_mis, L=L, L_cap=L_CAP,
                             tokens_match_records=True))
        json.dump(v, open(out / "_VERIFIED.json.tmp", "w"), indent=1); os.replace(out / "_VERIFIED.json.tmp", out / "_VERIFIED.json")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
