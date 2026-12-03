# 수정(2026-12-03): 온라인 교사 래퍼 검증(새 파일) — val 표본 몇 개(교사 A 생성분)로
#   (1) make_record 가 만든 user 텍스트 == 정답 생성기 기록 prompt.user (같은 명령·자차 값)
#   (2) 엔진 출력 토큰·은닉 vs 캐시(배치 16 추출 — 배치 1 과 비트 동일은 기대하지 않음, docs/latency/teacher_latency.md)
#   (3) 엔진별 시간.
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import online_teacher_nusc as OT  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="fast")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    idx = [json.loads(l) for l in open(OT.REPO / "data/nuscenes/laq_cache/_index/teacher_A.jsonl")]
    val = {e["token"]: e for e in idx if e.get("part", "").startswith("val")}
    recs = [r for r in OT.S.load_records(OT.S.resolve_data_dir(None), "val") if r["token"] in val][:a.n]
    t = OT.OnlineTeacherNusc(engine=a.engine, frame_dir=Path("/tmp/claude-500/hugsim_smoke_frames"))
    for k, r in enumerate(recs):
        m = re.match(r"Ego state: speed ([\d.]+) m/s, longitudinal acceleration ([+-][\d.]+) m/s\^2, yaw rate ([+-][\d.]+)",
                     r["prompt_parts"]["ego"])
        cmd = {v: k2 for k2, v in OT.C2.CMD_TEXT.items()}[r["prompt_parts"]["command"][9:-1]]
        cams = [OT.S.local_path(p) for p in r["cams"]]
        prev = [OT.S.local_path(p) for p in r["cams_prev"]] if r.get("prev_available") else None
        rec = t.make_record(k, cams, prev, cmd, tuple(float(x) for x in m.groups()) if m else None)
        same_user = rec["prompt"]["user"] == r["prompt"]["user"]
        hs, gen, tm = t(rec)
        cache = {f: torch.load(OT.REPO / f"data/nuscenes/laq_cache/{f}/{r['token']}.pt", weights_only=True)["hidden"]
                 for f in OT.LY.FOLDERS}
        cos = {f: round(float(torch.nn.functional.cosine_similarity(hs[f].float(), cache[f].float(), -1).mean()), 4)
               for f in OT.LY.FOLDERS}
        ntok = sum(x == y for x, y in zip(gen, val[r["token"]]["gen_ids"]))
        print(f"[{k}] user==record {same_user} grammar {tm['grammar_ok']} tok==cache {ntok}/547 wall {tm['wall']:.0f}ms "
              f"vis {tm.get('vision', 0):.0f} dec {tm.get('decode_total', 0):.0f} hid {tm.get('hidden', 0):.0f} "
              f"init {tm['init_s']:.1f}s cos {cos}", flush=True)
    print("max_mem_GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), round(torch.cuda.max_memory_reserved() / 2**30, 2))


if __name__ == "__main__":
    main()
