# 신규(2026-12-01): 씬별 성능평가 영상 manifest.json 생성 — 각 생성기(*_video_scene_20261201.py)가 남긴 meta.json 을 모은다.
#   수치는 meta.json(= 결과 파일에서 스크립트가 복사·집계한 값) 그대로 옮긴다.
import glob
import json
import os

WORK = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/thesis_videos_20261201"
OUT = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261201/manifest.json"
NUSC_RULE = ("결과를 보기 전에 고정: 대표 = 낮(설명에 night/rain 없음)∧회전 명령 표본 ≥ 5 장면 중 장면 L2 avg 중앙값(len//2, 11-25 규칙), "
             "악조건 = 설명에 night 또는 rain 장면 중 장면 L2 avg 중앙값, 충돌 = 장면 충돌 avg > 0 장면 중 장면 L2 avg 중앙값")
ORDER = {"nuScenes": 0, "NAVSIM": 1, "Bench2Drive": 2}


def main():
    items = []
    for f in sorted(glob.glob(os.path.join(WORK, "*.meta.json"))):
        m = json.load(open(f))
        if m["benchmark"] == "nuScenes":
            m["rule"] = NUSC_RULE
            m["rule_note"] = f"후보 {m['n_candidates']} 장면 중 선택"
        assert len(m["caption_ko"]) <= 60, m["caption_ko"]
        assert os.path.exists(os.path.join(os.path.dirname(OUT), m["mp4"])) and os.path.exists(os.path.join(os.path.dirname(OUT), m["poster"]))
        m["meta_file"] = f
        items.append(m)
    items.sort(key=lambda m: (ORDER[m["benchmark"]], m["mp4"]))
    json.dump(dict(created="2026-12-01", model="PseudoLanguage-VLA", resolution="1920x1080", codec="H.264 yuv420p +faststart",
                   videos=items), open(OUT, "w"), indent=1, ensure_ascii=False)
    for m in items:
        print(f"{m['benchmark']:11s} {m['duration_s']:5.1f}s {m['mp4']}  | {m['caption_ko']} ({len(m['caption_ko'])})")


if __name__ == "__main__":
    main()
