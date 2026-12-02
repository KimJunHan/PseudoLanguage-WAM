# 신규(2026-12-02): TGF 사전 등록 — 문서 자리표시(__DISP_TABLE__, __MODE__)를 train 정확도 결과로 채우고
#   `<!-- PREREG-END -->` 위쪽 바이트 sha256 을 prereg.json·prereg_copy.md 에 남긴다. 이미 있으면 거부(재등록은 사람 결정).
import hashlib, json, os, shutil, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOC = "docs/teacher_gaussian_perception_meanflow_20261202.md"
OUT = os.path.join(ROOT, "results/teacher_gauss_future_20261202")


def main():
    pj = os.path.join(OUT, "prereg.json")
    if os.path.exists(pj):
        raise SystemExit("prereg.json 이미 있음")
    acc = json.load(open(os.path.join(OUT, "disp_accuracy_train.json")))
    rows = ["| 집합 | n | 교사 변위 답 D (1/2/3 s, ADE) | 교사 텍스트 속도 등속 CV | 정지 0 |", "|---|---|---|---|---|"]
    for sub in ("all", "moving", "static"):
        r = acc[sub]
        f = lambda k: " / ".join(f"{r[f'{k}_t{s}_common']:.2f}" for s in (1, 2, 3)) + f" ({r[f'{k}_ADE_common']:.2f})"  # noqa: E731
        rows.append(f"| {sub} | {r['n']} | {f('D')} | {f('CV')} | {f('Z')} |")
    rows.append(f"(짝 {acc['n_pairs']} 물체, 1 s 변위 답 'na' {acc['n_disp_na']})")
    mv = acc["moving"]
    mode = "D" if mv["D_ADE_common"] < mv["CV_ADE_common"] else "CV"
    p = os.path.join(ROOT, DOC)
    s = open(p).read()
    assert "__DISP_TABLE__" in s and "__MODE__" in s
    s = s.replace("__DISP_TABLE__", "\n".join(rows)).replace("__MODE__", f"**{mode}**")
    open(p, "w").write(s)
    head = open(p, "rb").read().split(b"\n<!-- PREREG-END -->")[0]
    h = hashlib.sha256(head).hexdigest()
    json.dump(dict(doc=DOC, sha256=h, future_mode=mode, time=time.strftime("%F %T"),
                   rule="sha256 = 문서에서 '\\n<!-- PREREG-END -->' 앞 바이트"), open(pj, "w"), indent=1)
    shutil.copy(p, os.path.join(OUT, "prereg_copy.md"))
    print(mode, h)


if __name__ == "__main__":
    main()
