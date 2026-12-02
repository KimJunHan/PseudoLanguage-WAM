# 신규(2026-12-01): 학위논문 발표용 Bench2Drive 폐쇄 루프 경로별 영상 — 사용자 지시("PPT 성능평가 영상은 모두 씬별 영상으로").
#   b2d_video_dev10_20261125.py 의 사본을 고친 것(원본은 그대로). 바뀐 점:
#     - 자료 = 220 경로 폐쇄 루프 교사 폴드 A(evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220), 경로마다 저장 프레임
#       (save/<save_name>/images/*.jpg, 에이전트가 평가 중 직접 그린 6캠 + BEV) 위에 1920x1080 양식을 입힌다.
#     - 경로 선택 규칙(결과를 보기 전에 고정, select 단계):
#         범주: 성공 = Completed ∧ DS ≥ 99.99 / 감점 완주 = Completed ∧ DS < 99.99 / 실패 = status 가 'Failed' 로 시작
#         (Agent got blocked · TickRuntime(4000 tick 초과 = 경로 시간 초과) · deviated).
#         11-25 덱의 경로 3 개(25381·27494·25424, 220 결과가 나오기 전에 Dev10 에서 고른 것)는 유지하고 220 폴드 A 범주로
#         다시 이름 붙인다. 덱 경로가 없는 범주는 그 범주 안에서 sha1("RouteScenario_<id>") 가 가장 작은 경로 1 개를 더한다.
#     - DS·RC·벌점·상태·위반은 평가기 체크포인트 JSON(ckpt/n16/b2d220_s*of16.json) 값 그대로, 폴드 B 같은 경로 값은 참고로 함께.
#   새 추론·채점은 하지 않는다. CPU 만 쓴다.
# 사용(HiP-AD_refactor 에서):
#   python tools/visualization/b2d_video_scene_20261201.py select
#   python tools/visualization/b2d_video_scene_20261201.py render --route 25381
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_video_style_20261201 as S  # noqa: E402

EV = "/home1/irteam/data-vol1/src/HiP-AD/evaluation/b2d_grpo_full_s0_b2d220_fold{f}/b2d220"
OUTDIR = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261201"
WORK = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/thesis_videos_20261201"
SEL = f"{WORK}/b2d_sel.json"
DECK = ["25381", "27494", "25424"]
CATS = ["success", "penalized", "failure"]
CAT_KO = {"success": "성공(무감점 완주)", "penalized": "감점 완주", "failure": "실패(미완주)"}
SIM_HZ = 10      # 저장 프레임 = CARLA 20 Hz 의 2 tick 마다(파일 번호 2 씩 증가)
MAX_FR = 400     # 20 fps × 20 s
OUT_FPS = 20
INF_KO = {"collisions_layout": "구조물 충돌", "collisions_pedestrian": "보행자 충돌", "collisions_vehicle": "차량 충돌",
          "red_light": "신호 위반", "stop_infraction": "정지 표지 위반", "outside_route_lanes": "차로 이탈",
          "min_speed_infractions": "최소 속도 미달", "yield_emergency_vehicle_infractions": "긴급차 양보 위반",
          "scenario_timeouts": "시나리오 시간 초과", "route_dev": "경로 이탈", "vehicle_blocked": "정체(blocked)",
          "route_timeout": "경로 시간 초과"}


def records(fold):
    recs, src = {}, {}
    for f in sorted(glob.glob(os.path.join(EV.format(f=fold), "ckpt", "n16", "*.json"))):
        for r in json.load(open(f))["_checkpoint"]["records"]:
            assert r["route_id"] not in recs, r["route_id"]
            recs[r["route_id"]] = r
            src[r["route_id"]] = f
    assert len(recs) == 220, len(recs)
    return recs, src


def category(r):
    if r["status"] == "Completed":
        return "success" if r["scores"]["score_composed"] >= 99.99 else "penalized"
    assert r["status"].startswith("Failed"), r["status"]
    return "failure"


def cmd_select(a):
    recs, src = records("A")
    by = {c: [] for c in CATS}
    for rid, r in recs.items():
        by[category(r)].append(rid)
    chosen = []
    for rt in DECK:
        rid = f"RouteScenario_{rt}_rep0"
        chosen.append(dict(route=rt, category=category(recs[rid]), how="11-25 덱 경로 유지(220 결과 이전 선택)"))
    for c in CATS:
        if any(x["category"] == c for x in chosen):
            continue
        rid = min(by[c], key=lambda s: hashlib.sha1(s.split("_rep")[0].encode()).hexdigest())
        chosen.append(dict(route=rid.split("_")[1], category=c, how="범주 안 sha1(RouteScenario_<id>) 최소"))
    out = dict(rule=("범주(220 폴드 A): 성공 = Completed∧DS≥99.99, 감점 완주 = Completed∧DS<99.99, 실패 = Failed*. "
                     "11-25 덱 경로 25381·27494·25424 는 유지(220 결과 전 선택)하고 220 범주로 재분류, "
                     "덱 경로가 없는 범주는 sha1('RouteScenario_<id>') 최소 경로 1 개 추가."),
               counts={c: len(v) for c, v in by.items()}, chosen=chosen)
    os.makedirs(WORK, exist_ok=True)
    json.dump(out, open(SEL, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


def caption(route, scen, sc, cat):
    c = f"Route {route} {scen} · DS {sc['score_composed']:.1f} · RC {sc['score_route']:.1f} · {CAT_KO[cat].split('(')[0]}"
    if len(c) > 60:   # 60 자 상한: RC 를 뺀다
        c = f"Route {route} {scen} · DS {sc['score_composed']:.1f} · {CAT_KO[cat].split('(')[0]}"
    return c


def score_line(path):
    return open(path).readline().strip()


def cmd_render(a):
    sel = {x["route"]: x for x in json.load(open(SEL))["chosen"]}[a.route]
    rid = f"RouteScenario_{a.route}_rep0"
    recA, srcA = records("A")
    recB, srcB = records("B")
    rec, rb = recA[rid], recB[rid]
    d = glob.glob(os.path.join(EV.format(f="A"), "save", f"*_{rec['save_name']}"))
    assert len(d) == 1, d
    d = d[0]
    parts = rec["save_name"].split("_")
    town, scen = parts[3], parts[4]
    sc = rec["scores"]
    infr = {k: v for k, v in rec["infractions"].items() if v}
    imgs = sorted(glob.glob(os.path.join(d, "images", "*.jpg")))
    step = max(1, math.ceil(len(imgs) / MAX_FR))
    sel_imgs = imgs[::step]
    fps = OUT_FPS if len(sel_imgs) / OUT_FPS >= 10 else max(2.0, len(sel_imgs) / 10.0)
    speed = step * fps / SIM_HZ
    t_end = int(os.path.basename(imgs[-1])[:-4]) / 20.0
    cat = sel["category"]
    fdir = os.path.join(WORK, f"b2d_frames_A_{a.route}")
    shutil.rmtree(fdir, ignore_errors=True)
    os.makedirs(fdir)
    tot_A = score_line(os.path.join(EV.format(f="A"), "score.txt"))
    for k, p in enumerate(sel_imgs):
        im = S.canvas()
        dr = S.header(im, f"Bench2Drive 폐쇄 루프 · Route {a.route} · {town} · {scen}",
                      f"{S.MODEL} 최종(GRPO s0 EMA) · 220 경로 평가 · 교사 폴드 A · 범주: {CAT_KO[cat]}",
                      f"DS {sc['score_composed']:.2f}", f"{speed:g}배속 재생 · 저장 프레임 {SIM_HZ} Hz")
        src = Image.open(p).convert("RGB")
        fr = src.resize((1920, round(src.height * 1920 / src.width)), Image.LANCZOS)  # 1980x540 → 1920x524
        y0 = S.HEADER_H + 4
        im.paste(fr, (0, y0))
        t = int(os.path.basename(p)[:-4]) / 20.0
        dr.rectangle([1920 - 276, y0 + 8, 1920 - 12, y0 + 52], fill=S.NAVY)
        dr.text((1920 - 262, y0 + 10), f"t = {t:6.1f} s", font=S.font(26, True), fill=S.WHITE)
        yb = y0 + fr.height + 14
        # 왼쪽: 평가기 값
        S.panel(dr, [20, yb, 900, 1064], "경로 평가 결과 (평가기 체크포인트 JSON 그대로)")
        rows = [("Driving Score (DS)", f"{sc['score_composed']:.2f}"), ("Route Completion (RC)", f"{sc['score_route']:.2f}"),
                ("벌점 계수", f"{sc['score_penalty']:.3f}"), ("상태", rec["status"])]
        for j, (kk, vv) in enumerate(rows):
            dr.text((40, yb + 50 + j * 36), kk, font=S.font(22), fill=S.G2)
            dr.text((330, yb + 50 + j * 36), vv, font=S.font(23, True), fill=S.NAVY)
        yy = yb + 50 + 4 * 36 + 6
        txt = ", ".join(f"{INF_KO.get(kk, kk)} ×{len(v)}" for kk, v in infr.items()) or "없음"
        dr.text((40, yy), "위반: " + txt, font=S.font(20), fill=S.G1)
        dr.text((40, yy + 34), f"참고 · 교사 폴드 B 같은 경로: DS {rb['scores']['score_composed']:.2f} · "
                               f"RC {rb['scores']['score_route']:.2f} · {rb['status']}", font=S.font(18), fill=S.G2)
        dr.text((40, yy + 62), "폴드 A 220 경로 전체: " + tot_A.replace("[FULL] ", ""), font=S.font(17), fill=S.G3)
        # 오른쪽: 범례(에이전트가 그린 원본 표시 — 색은 원본 그대로라 글로만 설명) + 진행 막대
        S.panel(dr, [920, yb, 1900, 1064], "화면 읽는 법")
        lines = ["위 6캠 + BEV 는 평가 중 에이전트가 직접 저장한 원본 프레임(색 변경 없음)",
                 "· 카메라·BEV 의 파란 상자 = 예측 검출 상자, BEV 노란 상자 = 자차",
                 "· 빨간 선 = 시간 기준 계획 궤적, 하늘색 선 = 공간 기준 계획 경로",
                 "· BEV 초록 선 = 주변 객체 예측 이동, 분홍 원 = 경로 목표점",
                 "· BEV 왼쪽 아래 글자 = 경로 명령(LANEFOLLOW 등)"]
        for j, ln in enumerate(lines):
            dr.text((940, yb + 48 + j * 30), ln, font=S.font(19 if j else 19, j == 0), fill=S.G1)
        S.progress(dr, [940, 1016, 1880, 1028], t / max(t_end, 1e-6),
                   f"경과 {t:.1f} s / 기록 {t_end:.1f} s (시뮬레이션 시간)")
        im.save(os.path.join(fdir, f"{k:05d}.png"))
    stem = f"b2d220_foldA_route{a.route}_{scen}_{cat}"
    out = os.path.join(OUTDIR, stem + ".mp4")
    dur = S.encode(fdir, "%05d.png", fps, out, crf=22)
    pk = len(sel_imgs) // 3
    shutil.copy(os.path.join(fdir, f"{pk:05d}.png"), out.replace(".mp4", "_poster.png"))
    meta = dict(benchmark="Bench2Drive", scene_id=f"RouteScenario_{a.route} ({town}, {scen})", category=cat,
                rule=json.load(open(SEL))["rule"], selection=sel["how"], mp4=os.path.basename(out),
                poster=os.path.basename(out).replace(".mp4", "_poster.png"), duration_s=dur,
                playback=f"{speed:g}x (저장 프레임 10 Hz 중 {step} 장마다 1 장, {fps:g} fps)",
                metrics=dict(DS=sc["score_composed"], RC=sc["score_route"], penalty=sc["score_penalty"], status=rec["status"],
                             infractions={kk: len(v) for kk, v in infr.items()},
                             foldB_ref=dict(DS=rb["scores"]["score_composed"], RC=rb["scores"]["score_route"], status=rb["status"])),
                caption_ko=caption(a.route, scen, sc, cat),
                source=dict(checkpoint_json=srcA[rid], foldB_checkpoint_json=srcB[rid], frames=os.path.join(d, "images")),
                n_saved_frames=len(imgs), poster_frame=os.path.basename(sel_imgs[pk]))
    json.dump(meta, open(os.path.join(WORK, stem + ".meta.json"), "w"), indent=1, ensure_ascii=False)
    print("->", out, len(sel_imgs), "frames", dur, "s", f"{os.path.getsize(out) / 1e6:.1f} MB", f"{speed:g}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "render"])
    ap.add_argument("--route")
    a = ap.parse_args()
    cmd_select(a) if a.mode == "select" else cmd_render(a)
