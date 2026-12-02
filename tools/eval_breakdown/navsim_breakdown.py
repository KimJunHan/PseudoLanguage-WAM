# 수정(2026-12-01): 새 파일 — NAVSIM 최종(navtest 90.60 / navhard 35.35, _safetyfilter_ec_switch 3 시드) 공식 EPDMS CSV 의 세분.
#   (1) 날씨: NAVSIM(OpenScene/nuPlan) 메타데이터에 날씨 필드가 없다(navsim_logs 프레임 키 확인) → 날씨는 '불가'.
#       조명만 대리 지표로: 프레임 UTC timestamp(μs) + map_location 도시 좌표 → NOAA 근사식 태양 고도각, ≥ 0° Day, < 0° Night(사전 고정).
#   (2) NC 실패의 상대 종류: navsim PDM 채점기(devkit 0a380a9, pdm_scorer._calculate_no_at_fault_collision)는 과실 충돌 상대가
#       AGENT_TYPES(차량·보행자·자전거)면 NC = 0, 정적 물체(콘·방벽·공사 표지·일반 물체)면 0.5, 여러 개면 최솟값.
#       그래서 token 별 NC ∈ {0, 0.5, 1} 로 '행위자 종류 충돌' vs '정적 물체만 충돌'을 정확히 가를 수 있다.
#       상대의 '움직임'(정차 차량 vs 주행 차량, CollisionType.STOPPED_TRACK_COLLISION 등)은 CSV 에 없다 → 채점기 재실행(계측) 필요, 여기선 불가로 보고.
#   입력(읽기만): evaluation/grpo_navsim_safe_20261116/full_s{0,1,2}{,_navhard}_safetyfilter_ec_switch/epdms/*.csv,
#                 datasets/navsim/openscene/navsim_logs/test/*.pkl, navhard_two_stage/openscene_meta_datas/*.pkl
import glob, json, math, os, pickle, sys, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, NAVSIM_CITY

EV = "evaluation/grpo_navsim_safe_20261116"
DATA = "/home1/irteam/data-vol1/datasets/navsim/openscene"
SUB = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
       "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort"]


def solar_elev(ts_us, lat, lon):
    dt = datetime.fromtimestamp(ts_us / 1e6, tz=timezone.utc)
    doy = dt.timetuple().tm_yday
    hour = dt.hour + dt.minute / 60 + dt.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return 90 - math.degrees(math.acos(max(-1, min(1, cz))))


def token_table():
    cache = os.path.join(OUT_ROOT, "navsim", "token_time.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    T = {}
    files = sorted(glob.glob(f"{DATA}/navsim_logs/test/*.pkl")) + sorted(glob.glob(f"{DATA}/navhard_two_stage/openscene_meta_datas/*.pkl"))
    for f in files:
        for fr in pickle.load(open(f, "rb")):  # 공식 데이터셋 메타(로컬 다운로드본)
            T[fr["token"]] = [int(fr["timestamp"]), fr["map_location"], fr["log_name"]]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(T, open(cache, "w"))
    return T


def light_of(tok, T):
    if tok not in T:
        return None, None
    ts, loc, _ = T[tok]
    lat, lon = NAVSIM_CITY[loc]
    e = solar_elev(ts, lat, lon)
    return ("Day" if e >= 0 else "Night"), e


def nc_split(nc):
    nc = np.asarray(nc, float)
    return {"n": int(len(nc)), "NC0_agent": int((nc == 0).sum()), "NC05_static_only": int((nc == 0.5).sum()),
            "NC1": int((nc == 1).sum()), "other": int((~np.isin(nc, [0, 0.5, 1])).sum())}


def main():
    os.chdir(ROOT)
    T = token_table()
    out = {"weather": "불가: OpenScene/nuPlan 프레임 메타데이터(키: " + ", ".join(sorted(pickle.load(open(sorted(glob.glob(f'{DATA}/navsim_logs/test/*.pkl'))[0], 'rb'))[0].keys())) + ")에 날씨·강수 필드 없음",
           "lighting_rule": "UTC timestamp + 도시 좌표 → 태양 고도각(NOAA 근사), ≥0° Day, <0° Night",
           "nc_rule": "NC=0 → AGENT_TYPES(차량·보행자·자전거) 과실 충돌, NC=0.5 → 정적 물체(콘·방벽·공사표지·일반물체)만, devkit pdm_scorer L410",
           "seeds": {}}
    for s in range(3):
        r = {}
        f = glob.glob(f"{EV}/full_s{s}_safetyfilter_ec_switch/epdms/*.csv"); assert len(f) == 1
        df = pd.read_csv(f[0], index_col=0)
        avg = df[df.token == "average_all_frames"].iloc[0]; df = df[df.token != "average_all_frames"].copy()
        assert len(df) == 12146 and df.valid.all()
        assert abs(df.score.mean() - float(avg.score)) < 1e-9, "token 평균 ≠ CSV 평균 행"
        lt = [light_of(t, T) for t in df.token]
        miss = sum(1 for x in lt if x[0] is None)
        df["light"] = [x[0] for x in lt]; df["elev"] = [x[1] for x in lt]
        r["navtest"] = {"src": f[0], "EPDMS": 100 * float(avg.score), "n_tokens": len(df), "n_missing_time": miss,
                        "nc_split": nc_split(df.no_at_fault_collisions), "lighting": {}}
        for L in ("Day", "Night"):
            d = df[df.light == L]
            r["navtest"]["lighting"][L] = {"n_tokens": int(len(d)), "n_logs": int(len({T[t][2] for t in d.token})),
                                          "EPDMS_token_mean": 100 * float(d.score.mean()) if len(d) else None,
                                          **{k: 100 * float(d[k].mean()) for k in SUB}, "nc_split": nc_split(d.no_at_fault_collisions)}
        # navhard 두 단계
        f2 = glob.glob(f"{EV}/full_s{s}_navhard_safetyfilter_ec_switch/epdms/*.csv"); assert len(f2) == 1
        dh = pd.read_csv(f2[0], index_col=0)
        txt = open(f"{EV}/full_s{s}_navhard_safetyfilter_ec_switch/epdms/navhard_epdms.txt").read()
        comb = float(txt.split("(combined) = ")[1].split()[0])
        dh = dh[dh.token.str.len().isin([16, 17])].copy()
        st1 = dh[dh["no_at_fault_collisions_stage_one"].notna()]; st2 = dh[dh["no_at_fault_collisions_stage_two"].notna()]
        r["navhard"] = {"src": f2[0], "EPDMS_combined": 100 * comb, "n_stage1": len(st1), "n_stage2": len(st2),
                        "nc_split_stage1": nc_split(st1["no_at_fault_collisions_stage_one"]),
                        "nc_split_stage2": nc_split(st2["no_at_fault_collisions_stage_two"]), "lighting": {}}
        for nm, d, col in (("stage1", st1, "stage_one"), ("stage2", st2, "stage_two")):
            lt = [light_of(t, T) for t in d.token]
            r["navhard"][f"n_missing_time_{nm}"] = sum(1 for x in lt if x[0] is None)
            d = d.assign(light=[x[0] for x in lt])
            for L in ("Day", "Night"):
                e = d[d.light == L]
                r["navhard"]["lighting"].setdefault(L, {})[nm] = {
                    "n_tokens": int(len(e)), "nc_split": nc_split(e[f"no_at_fault_collisions_{col}"]),
                    **{k: (100 * float(e[f"{k}_{col}"].mean()) if len(e) else None) for k in SUB}}
        out["seeds"][s] = r
        nt = r["navtest"]
        print(f"[s{s}] navtest {nt['EPDMS']:.2f} 시간없음 {nt['n_missing_time']} Day {nt['lighting']['Day']['n_tokens']} "
              f"{nt['lighting']['Day']['EPDMS_token_mean']:.2f} Night {nt['lighting']['Night']['n_tokens']} {nt['lighting']['Night']['EPDMS_token_mean']} "
              f"NC {nt['nc_split']} | navhard {r['navhard']['EPDMS_combined']:.2f} 시간없음 {r['navhard']['n_missing_time_stage1']}/{r['navhard']['n_missing_time_stage2']} "
              f"NC s1 {r['navhard']['nc_split_stage1']} s2 {r['navhard']['nc_split_stage2']}", flush=True)
    json.dump(out, open(os.path.join(OUT_ROOT, "navsim", "navsim_breakdown.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
