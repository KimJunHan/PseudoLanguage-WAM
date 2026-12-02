# 수정(2026-12-02): 새 파일 — 단계 ① 재선별 사전 등록 부록(선택 군·새 교사 npz sha256 명시)을 선별 '기동 전'에 쓰고 해시를 고정. CPU.
"""사용: python make_prereg.py <arm> <npz> <calib> <gen>
출력: results/teacher_staged_rollout_20261202/prereg_stage1_addendum.md(+ .sha256),
      선별 도구가 읽는 등록 파일: screens/p3/prereg_addendum.json, screens/p3b/prereg_p3b.json, l1/prereg.json (sha256 = 이 부록).
이미 부록이 있으면 멈춘다(재작성 금지 — 같은 교사 답으로 두 번 등록하지 않음)."""
import hashlib
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RD = os.path.join(ROOT, os.environ.get("ROLL_RD", "results/teacher_staged_rollout_20261202"))   # ROLL_RD = 스모크 전용
DOC = os.path.join(ROOT, "docs/teacher_staged_rollout_20261202.md")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(arm, npz, calib, gen):
    out = os.path.join(RD, "prereg_stage1_addendum.md")
    if os.path.exists(out):
        raise SystemExit(f"이미 있음: {out}")
    doc_prereg = open(os.path.join(RD, "PREREG.sha256")).read().split()[0]
    sel = os.path.join(RD, "selection.json")
    S = json.load(open(sel))
    assert S["status"] == "selected" and S["selected"] == arm, S.get("status")
    lines = [
        "# 단계 ① 재선별 사전 등록 부록 (자동 작성 — 선별 기동 전, 선별 결과 미열람)",
        "",
        f"- 작성 시각: {time.strftime('%F %T')}",
        f"- 본 설계·규칙: docs/teacher_staged_rollout_20261202.md §0–§4 (PREREG sha256 {doc_prereg})",
        f"- 선택 군: **{arm}** (selection.json sha256 {sha(sel)}; 순위 {S.get('rank')}; 판정 파일 {S['arms'][arm]['judge_file']})",
        f"- 개선 교사 생성 답: {os.path.relpath(gen, ROOT)} sha256 {sha(gen)}",
        f"- **새 교사 기하 npz: {os.path.relpath(npz, ROOT)} sha256 {sha(npz)}**",
        f"- 보정 json: {os.path.relpath(calib, ROOT)} sha256 {sha(calib)}",
        f"- 표본 집합: results/teacher_staged_rollout_20261202/token_sets.json sha256 {sha(os.path.join(RD, 'token_sets.json'))}",
        "- 선별 절차·군: 원 선별 그대로 — P3(b4c62642…·3979b8da…), P3b(808c1316…), L1(a5868547…). **판정 문턱 = 설계 §3.4 중간 문턱(stage1_judge.py)**; 원 도구 판정은 보고만.",
        "  군 T(이 npz) / S(장면 Sattolo 섞기, 원 도구 seed 0) / O(교사 0·끔), 시드 0·1·2, 집합 = 교사 미학습 장면(P3 102 장면 4,098, L1 36 장면 1,451).",
        "- 단계 ① 통과 = P3·P3b·L1 중 하나 이상이 §3.4 PASS(stage1_judge.json). val 은 이 부록으로 보지 않는다.",
    ]
    open(out, "w").write("\n".join(lines) + "\n")
    h = sha(out)
    open(out + ".sha256", "w").write(f"{h}  {os.path.basename(out)}\n")
    rec = dict(doc=os.path.relpath(out, ROOT), sha256=h, arm=arm, npz_sha256=sha(npz), time=time.strftime("%F %T"))
    for p in ("screens/p3/prereg_addendum.json", "screens/p3b/prereg_p3b.json", "l1/prereg.json"):
        fp = os.path.join(RD, p); os.makedirs(os.path.dirname(fp), exist_ok=True)
        json.dump(rec, open(fp, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
