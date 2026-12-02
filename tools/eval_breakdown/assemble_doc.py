# 수정(2026-12-01): 새 파일 — doc_template.md 의 {{자리}} 를 tables_autogen.md·summary_nusc.json·closedloop_220.json 값으로 채워
#   docs/thesis_results_tables_20261201.md 를 만든다. 값이 없는 자리는 '[TBD: 계산 중]' 으로 남긴다(조용히 지우지 않음).
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, B2D_WEATHERS

TPL = os.path.join(OUT_ROOT, "doc_template.md")
OUT = os.path.join(ROOT, "docs", "thesis_results_tables_20261201.md")


def main():
    s = open(TPL).read()
    auto = open(os.path.join(OUT_ROOT, "tables_autogen.md")).read()
    blocks = {}
    for m in re.finditer(r"<!-- (\w+) -->\n(.*?)(?=\n\n<!--|\Z)", auto, re.S):
        blocks[m.group(1)] = m.group(2).strip()
    # 수정(2026-12-01): 공식 속성 기준 동적/정적 표 조각(make_motion_attr_report.py)도 블록으로 읽는다
    fa = os.path.join(OUT_ROOT, "tables_motion_attr.md")
    if os.path.exists(fa):
        for m in re.finditer(r"<!-- (\w+) -->\n(.*?)(?=\n\n<!--|\Z)", open(fa).read(), re.S):
            blocks[m.group(1)] = m.group(2).strip()
    S = json.load(open(os.path.join(OUT_ROOT, "summary_nusc.json")))
    def ms(md, k, nd=4):
        x = S["nusc"][md][k]
        return "[TBD: 계산 중]" if x is None else f"{x['mean']:.{nd}f} ± {x['std']:.{nd}f}"
    rep = {}
    for key, md in (("lidar", "LiDAR token"), ("radar", "Radar token"), ("lang", "Language final")):
        rep[f"{key}_mAP"] = ms(md, "mAP"); rep[f"{key}_NDS"] = ms(md, "NDS")
        rep[f"{key}_map"] = ms(md, "map_mAP"); rep[f"{key}_AMOTA"] = ms(md, "AMOTA")
    for k in ("nusc_main", "nusc_weather", "nusc_motion", "nusc_gate0", "nusc_main_pending", "nusc_weather_pending", "nusc_motion_pending", "nusc_motion_attr"):
        rep[k] = blocks.get(k, "[TBD: 계산 중]")
    B = json.load(open(os.path.join(OUT_ROOT, "b2d", "closedloop_220.json")))
    row = lambda o: f"{o['DS']:.2f} | {o['SR']:.2f} | {o['Efficiency']:.2f} | {o['Comfort']:.2f}"
    rep["b2d_A"] = row(B["folds"]["A"]["overall"]); rep["b2d_B"] = row(B["folds"]["B"]["overall"])
    rep["b2d_M"] = "**" + row(B["mean_AB"]["overall"]).replace(" | ", "** | **") + "**"
    hip = {"Merging": 50.00, "Overtaking": 84.44, "Emergency_Brake": 83.33, "Give_Way": 40.00, "Traffic_Signs": 72.10}
    lines = []
    for a in ("Merging", "Overtaking", "Emergency_Brake", "Give_Way", "Traffic_Signs"):
        A, Bf = B["folds"]["A"]["ability"][a], B["folds"]["B"]["ability"][a]
        if a == "Traffic_Signs":
            f = lambda r: f"[{r['lower_bound']:.2f}, {r['upper_bound']:.2f}]"
            mean = f"[{(A['lower_bound'] + Bf['lower_bound']) / 2:.2f}, {(A['upper_bound'] + Bf['upper_bound']) / 2:.2f}]"
            lines.append(f"| Traffic Sign (경계) | {A['n_routes']} | {hip[a]:.2f} | {f(A)} | {f(Bf)} | {mean} |")
        else:
            lines.append(f"| {a.replace('_', ' ')} | {A['n_routes']} | {hip[a]:.2f} | {A['SR']:.2f} | {Bf['SR']:.2f} | {(A['SR'] + Bf['SR']) / 2:.2f} |")
    lines.append("| 평균(Mean) | | 65.98 | [TBD: Traffic Sign 확정 후] | [TBD] | [TBD] |")
    rep["b2d_ability"] = "\n".join(lines)
    lo = [sum(B["folds"][f]["ability"][a]["SR"] for a in ("Merging", "Overtaking", "Emergency_Brake", "Give_Way")) for f in "AB"]
    rep["b2d_ab_mean_bounds"] = "; ".join(
        f"폴드 {f} [{(lo[i] + B['folds'][f]['ability']['Traffic_Signs']['lower_bound']) / 5:.2f}, {(lo[i] + B['folds'][f]['ability']['Traffic_Signs']['upper_bound']) / 5:.2f}]"
        for i, f in enumerate("AB"))
    L = ["| 날씨 | 경로 수 | DS A / B / 평균 | SR (%) A / B / 평균 | 효율 A / B / 평균 | 안락감 A / B / 평균 | 근거 |", "|---|---|---|---|---|---|---|"]
    for w in ["overall"] + B2D_WEATHERS:
        a = B["folds"]["A"]["overall" if w == "overall" else "weather"]; b = B["folds"]["B"]["overall" if w == "overall" else "weather"]
        m = B["mean_AB"]["overall" if w == "overall" else "weather"]
        if w != "overall":
            a, b, m = a[w], b[w], m[w]
        L.append(f"| {'전체' if w == 'overall' else w} | {a['n_routes']} | " +
                 " | ".join(f"{a[k]:.2f} / {b[k]:.2f} / {m[k]:.2f}" for k in ("DS", "SR", "Efficiency", "Comfort")) +
                 " | `results/eval_breakdown_20261201/b2d/closedloop_220.json` |")
    rep["b2d_weather"] = "\n".join(L)
    L = ["| 날씨 | 폴드 | 동적 충돌 건수(차량 + 보행자) | 동적 충돌 경로 수 | 동적 /km | 정적(배치물) 충돌 건수 | 정적 충돌 경로 수 | 정적 /km |", "|---|---|---|---|---|---|---|---|"]
    for w in ["overall"] + B2D_WEATHERS:
        for f in "AB":
            o = B["folds"][f]["overall"] if w == "overall" else B["folds"][f]["weather"][w]
            L.append(f"| {'전체' if w == 'overall' else w} | {f} | {o['col_dynamic']} ({o['col_vehicle']} + {o['col_pedestrian']}) | {o['routes_with_dynamic_col']} | "
                     f"{o['col_dynamic_per_km']:.2f} | {o['col_static']} | {o['routes_with_static_col']} | {o['col_static_per_km']:.2f} |")
    rep["b2d_coll"] = "\n".join(L)
    rep["pending_fig"] = "그림(관문 대기 전용, 본문 제외): `docs/figures/eval_20261201/pending_nusc.{png,pdf}` — 언어 최종 / 언어+DN / +C2(빗금 TBD)."
    rep.setdefault("nusc_weather_notes", "")
    rep.setdefault("nusc_motion_notes", "")
    for k, v in rep.items():
        s = s.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{(\w+)\}\}", s)
    for k in left:
        s = s.replace("{{" + k + "}}", "[TBD: 계산 중]")
    open(OUT, "w").write(s)
    print("문서:", OUT, "남은 자리:", left)


if __name__ == "__main__":
    main()
