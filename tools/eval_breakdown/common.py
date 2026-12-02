# 수정(2026-12-01): 새 파일 — 학위논문 평가 세분(날씨별·동적/정적) 공통 규칙. 결과를 보기 전에 고정한 규칙이다(docs/thesis_results_tables_20261201.md §0).
#   기존 결과 파일(results_nusc.json, submission_vector.json, results.pkl, merged.json, EPDMS CSV)만 읽는다. GPU 불필요.
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_ROOT = os.path.join(ROOT, "results", "eval_breakdown_20261201")

# ---------------- 사전 고정 규칙 ----------------
SPEED_TH = 0.5            # m/s, GT 속력 문턱(동적 ≥ 0.5, 정적 < 0.5, NaN = 미상)
PRED_ASSIGN_DIST = 2.0    # m, 예측 상자를 같은 클래스 최근접 GT 중심에 붙이는 거리(devkit TP 거리 문턱과 같음)

# nuScenes 날씨·조명: scene description 소문자. 'night' → Night, 아니면 'rain' → Rain, 그 외 Day(night&rain → Night).
#   tools/eval_nusc_breakdown.py(2026-10-09) 와 같은 규칙.
def nusc_weather(desc):
    d = desc.lower()
    if "night" in d:
        return "Night"
    if "rain" in d:
        return "Rain"
    return "Day"

NUSC_WEATHERS = ["Day", "Rain", "Night"]

# B2D 경로 날씨: 경로 xml 의 <weather> (220 경로 모두 시작·끝 같음). 위에서부터 먼저 걸리는 것.
#   Night: sun_altitude_angle < 0 → Rain: precipitation ≥ 30 → Fog: fog_density ≥ 50 → Clear(그 외, 저고도 해 포함)
def b2d_weather(w):
    if float(w["sun_altitude_angle"]) < 0:
        return "Night"
    if float(w["precipitation"]) >= 30:
        return "Rain"
    if float(w["fog_density"]) >= 50:
        return "Fog"
    return "Clear"

B2D_WEATHERS = ["Clear", "Rain", "Fog", "Night"]

# NAVSIM 조명(대리 지표): 메타데이터에 날씨가 없다. UTC timestamp + 도시 좌표로 태양 고도각 계산, ≥ 0° Day, < 0° Night.
NAVSIM_CITY = {  # map_location → (위도, 경도)
    "us-nv-las-vegas-strip": (36.1147, -115.1728),
    "us-ma-boston": (42.3366, -71.0578),
    "us-pa-pittsburgh-hazelwood": (40.4153, -79.9439),
    "sg-one-north": (1.2995, 103.7872),
}

# nuScenes 모델 목록(결정적 평가 + train 선택 splat rescore, val 1 회). 키 = (모델, 시드)
NUSC_MODELS = {}
for s in range(3):
    NUSC_MODELS[f"lang_final_s{s}"] = f"results/eval_prevfinal_m{s}_ema_det_sel"
    NUSC_MODELS[f"lang_dn_s{s}"] = f"results/eval_hipad_nusc_dnfinal_lang_stage3_sft_mcmc_s{s}_ema_det_sel"
    NUSC_MODELS[f"lidar_s{s}"] = f"results/eval_hipad_nusc_token_lidar_e3_nuim_stage3_sft_mcmc_s{s}_ema_det_sel"
    NUSC_MODELS[f"radar_s{s}"] = f"results/eval_hipad_nusc_token_radar_e3_nuim_stage3_sft_mcmc_s{s}_ema_det_sel"
# A1 절제: 언어 최종 시드 0, 같은 splat 설정 + qwen_token_attn.eval_gate_scale=0.0 (추적 산출 없음)
NUSC_MODELS["lang_final_gate0_s0"] = "results/pseudo3d_20261117/gate0_m0"

NUSC_TEST_CONFIG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
