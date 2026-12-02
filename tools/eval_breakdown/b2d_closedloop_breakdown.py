# 수정(2026-12-01): 새 파일 — Bench2Drive 220 폐쇄 루프(폴드 A·B 기존 결과)를 날씨별·능력별·충돌 상대별로 나눈다. CARLA 불필요.
#   입력(읽기만): evaluation/b2d_grpo_full_s0_b2d220_fold{A,B}/b2d220/{score_n16/merged.json, routes/n16/*.xml, save/*/metric_info.json}
#   지표 정의는 Bench2Drive 공식 도구를 그대로 따른다:
#     DS = 경로 score_composed 평균, SR = statistic_route_json.is_success(Completed/Perfect 이고 min_speed 외 위반 없음),
#     효율 = efficiency_smoothness_benchmark.read_from_json(min_speed_infractions 의 % 값 평균, 공식 코드의 >1000 % 값 제외 규칙 포함, 경로 평균),
#     안락감 = seg_compute_comfort_metric(metric_info.json, 20 틱 구간 통과 비율, 경로 평균),
#     능력 = ability_benchmark.Ability 시나리오 목록의 성공률. 'Traffic_Signs' 는 교차로 통과 지점을 CARLA 지도(GlobalRoutePlanner)로
#       구해야 해서 여기서는 계산 불가 → 하한(완주 100 %·정지/신호 위반 없음)·상한(정지/신호 위반 없음 + 시나리오 목록 성공 조건 무시)으로만 보고.
#   날씨(사전 고정, common.b2d_weather): Night(태양 고도 < 0) → Rain(강수 ≥ 30) → Fog(안개 ≥ 50) → Clear.
#   충돌 상대: collisions_vehicle·collisions_pedestrian = 동적 행위자 종류(차량·보행자), collisions_layout = 정적 배치물(사용자 정의).
#     주의: 기록에는 상대의 충돌 순간 속도가 없다 → 정차 차량과의 충돌도 '차량'으로 들어간다(움직임 기준 분리는 불가, 문서에 명시).
#   사용: python tools/eval_breakdown/b2d_closedloop_breakdown.py
import glob, importlib.util, json, os, re, sys
import xml.etree.ElementTree as ET
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, b2d_weather, B2D_WEATHERS

FOLDS = {"A": "evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220", "B": "evaluation/b2d_grpo_full_s0_b2d220_foldB/b2d220"}


def load_official():
    # 공식 Bench2Drive 도구를 import(ability_benchmark 는 carla 를 import 하므로 Ability 표만 소스에서 읽는다)
    spec = importlib.util.spec_from_file_location("es", os.path.join(ROOT, "bench2drive/tools/efficiency_smoothness_benchmark.py"))
    es = importlib.util.module_from_spec(spec); spec.loader.exec_module(es)
    src = open(os.path.join(ROOT, "bench2drive/tools/ability_benchmark.py")).read()
    m = re.search(r"Ability = (\{.*?\n\})", src, re.S)
    import ast
    Ability = ast.literal_eval(m.group(1))  # 저장소 안 공식 도구의 리터럴 dict
    return es, Ability


def is_success(r):  # bench2drive/tools/statistic_route_json.py 와 같음
    if r["status"] not in ("Completed", "Perfect"):
        return False
    return all(len(v) == 0 or k == "min_speed_infractions" for k, v in r["infractions"].items())


def route_eff(r):  # efficiency_smoothness_benchmark.read_from_json 과 같은 식(경로 하나)
    v = []
    for s in r["infractions"]["min_speed_infractions"]:
        n = re.search(r"\b\d+\.?\d*%", s)
        x = float(n.group().rstrip("%"))
        if x > 1000:   # 공식 코드 규칙
            continue
        v.append(x)
    return (sum(v) / len(v)) if v else None


def main():
    os.chdir(ROOT)
    es, Ability = load_official()
    out = {"rules": {"weather": "Night: sun_altitude<0 → Rain: precipitation≥30 → Fog: fog_density≥50 → Clear",
                     "collision": "vehicle+pedestrian = 동적 행위자 종류, layout = 정적 배치물"}, "folds": {}}
    for f, d in FOLDS.items():
        recs = json.load(open(os.path.join(d, "score_n16/merged.json")))["_checkpoint"]["records"]
        assert len(recs) == 220
        routes = {}
        for x in glob.glob(os.path.join(d, "routes/n16/*.xml")):
            for rt in ET.parse(x).getroot().findall("route"):
                ws = [w.attrib for w in rt.find("weathers").findall("weather")]
                assert all(b2d_weather(w) == b2d_weather(ws[0]) for w in ws)
                routes[rt.get("id")] = {"weather": b2d_weather(ws[0]), "weather_params": ws[0],
                                        "scenario": rt.find("scenarios").find("scenario").get("type"), "town": rt.get("town")}
        assert len(routes) == 220
        saves = os.listdir(os.path.join(d, "save"))
        rows = []
        for r in recs:
            rid = r["route_id"].split("_")[1]
            info = routes[rid]
            assert info["scenario"] == r["scenario_name"].rsplit("_", 1)[0], (rid, info["scenario"], r["scenario_name"])
            cand = [s for s in saves if s.endswith(r["save_name"])]
            assert len(cand) == 1, (r["save_name"], cand)
            mi = os.path.join(d, "save", cand[0], "metric_info.json")
            jd = json.load(open(mi))
            td = {k: [] for k in ("acceleration", "angular_velocity", "forward_vector", "right_vector", "location", "rotation")}
            for k, v in jd.items():
                for kk in td:
                    td[kk].append(v[kk])
            td = {k: np.array(v) for k, v in td.items()}
            comfort = es.seg_compute_comfort_metric(**td)
            inf = r["infractions"]
            rows.append({"route": rid, "scenario": info["scenario"], "weather": info["weather"], "town": info["town"],
                         "status": r["status"], "ds": r["scores"]["score_composed"], "rc": r["scores"]["score_route"],
                         "success": is_success(r), "eff": route_eff(r), "comfort": float(comfort),
                         "n_col_vehicle": len(inf["collisions_vehicle"]), "n_col_ped": len(inf["collisions_pedestrian"]),
                         "n_col_layout": len(inf["collisions_layout"]), "red_light": len(inf["red_light"]),
                         "stop": len(inf["stop_infraction"]), "km": r["meta"]["route_length"] / 1000.0})

        def summ(rs):
            if not rs:
                return None
            effs = [x["eff"] for x in rs if x["eff"] is not None]
            km = sum(x["km"] for x in rs)
            nd = sum(x["n_col_vehicle"] + x["n_col_ped"] for x in rs); ns = sum(x["n_col_layout"] for x in rs)
            return {"n_routes": len(rs), "DS": float(np.mean([x["ds"] for x in rs])), "SR": 100 * float(np.mean([x["success"] for x in rs])),
                    "Efficiency": float(np.mean(effs)) if effs else None, "n_eff_routes": len(effs),
                    "Comfort": 100 * float(np.mean([x["comfort"] for x in rs])),
                    "col_dynamic": nd, "col_vehicle": sum(x["n_col_vehicle"] for x in rs), "col_pedestrian": sum(x["n_col_ped"] for x in rs),
                    "col_static": ns, "routes_with_dynamic_col": sum(1 for x in rs if x["n_col_vehicle"] + x["n_col_ped"] > 0),
                    "routes_with_static_col": sum(1 for x in rs if x["n_col_layout"] > 0),
                    "km_driven_route_length": km,
                    "col_dynamic_per_km": nd / km if km else None, "col_static_per_km": ns / km if km else None}
        res = {"overall": summ(rows), "weather": {w: summ([x for x in rows if x["weather"] == w]) for w in B2D_WEATHERS}}
        ab = {}
        for a_, sc in Ability.items():
            rs = [x for x in rows if x["scenario"] in sc]
            if a_ == "Traffic_Signs":
                lo = [x["rc"] >= 100 and x["red_light"] == 0 and x["stop"] == 0 for x in rs]
                hi = [x["red_light"] == 0 and x["stop"] == 0 and x["rc"] > 0 for x in rs]
                ab[a_] = {"n_routes": len(rs), "lower_bound": 100 * float(np.mean(lo)), "upper_bound": 100 * float(np.mean(hi)),
                          "note": "교차로 통과 지점(CARLA 지도 필요)을 모름 → 경계값만"}
            else:
                ab[a_] = {"n_routes": len(rs), "SR": 100 * float(np.mean([x["success"] for x in rs]))}
        res["ability"] = ab
        # 공식 값과 대조
        res["check"] = {"DS_from_merged": json.load(open(os.path.join(d, "score_n16/merged.json")))["driving score"],
                        "SR_from_merged": 100 * json.load(open(os.path.join(d, "score_n16/merged.json")))["success rate"]}
        assert abs(res["check"]["DS_from_merged"] - res["overall"]["DS"]) < 1e-6
        assert abs(res["check"]["SR_from_merged"] - res["overall"]["SR"]) < 1e-6
        res["routes"] = rows
        out["folds"][f] = res
        o = res["overall"]
        print(f"[{f}] DS {o['DS']:.2f} SR {o['SR']:.2f} Eff {o['Efficiency']:.2f} Comfort {o['Comfort']:.2f} col dyn {o['col_dynamic']} static {o['col_static']}")
        for w in B2D_WEATHERS:
            x = res["weather"][w]
            print(f"   {w}: n {x['n_routes']} DS {x['DS']:.2f} SR {x['SR']:.1f} Eff {x['Efficiency']} Comfort {x['Comfort']:.1f}")
        print("   ability", {k: v.get("SR", (v.get("lower_bound"), v.get("upper_bound"))) for k, v in ab.items()})
    # 두 폴드 평균
    def avg2(a_, b_):
        if isinstance(a_, dict):
            return {k: avg2(a_[k], b_[k]) for k in a_ if k in b_}
        if isinstance(a_, (int, float)) and isinstance(b_, (int, float)) and not isinstance(a_, bool):
            return (a_ + b_) / 2
        return None
    A, B = out["folds"]["A"], out["folds"]["B"]
    out["mean_AB"] = {"overall": avg2(A["overall"], B["overall"]), "weather": avg2(A["weather"], B["weather"]),
                      "ability": avg2(A["ability"], B["ability"])}
    os.makedirs(os.path.join(OUT_ROOT, "b2d"), exist_ok=True)
    json.dump(out, open(os.path.join(OUT_ROOT, "b2d", "closedloop_220.json"), "w"), indent=1, ensure_ascii=False)
    m = out["mean_AB"]["overall"]
    print(f"[평균] DS {m['DS']:.2f} SR {m['SR']:.2f} Eff {m['Efficiency']:.2f} Comfort {m['Comfort']:.2f}")


if __name__ == "__main__":
    main()
