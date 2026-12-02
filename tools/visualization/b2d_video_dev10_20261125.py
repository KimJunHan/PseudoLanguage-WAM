# 신규(2026-11-25): 학위논문 발표용 Bench2Drive 폐쇄 루프 평가 영상 — 사용자 지시(데이터셋별 평가 영상, CPU 전용).
#   최종 B2D 모델(GRPO full_s0 EMA)의 Dev10 폐쇄 루프 실행이 저장한 프레임(save/<route>/images/*.jpg: 6캠 + BEV,
#   에이전트가 평가 중 직접 그린 것)을 그대로 쓰고, 위에 캡션 띠(경로·시나리오·교사 폴드·DS/RC·위반 항목·재생 배속)를 붙인다.
#   DS·RC·상태·위반은 평가기 체크포인트 JSON(ckpt/n2/dev10_s*of2.json)의 값 그대로다. 새 추론·채점은 하지 않는다.
# 사용: python tools/visualization/b2d_video_dev10_20261125.py --fold A --route 25381
import argparse
import glob
import json
import math
import os
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

EV = "/home1/irteam/data-vol1/src/HiP-AD/evaluation/b2d_grpo_full_s0_dev10_fold{f}/dev10"
OUTDIR = "/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/videos_20261125"
WORK = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/thesis_videos_20261125"
FFMPEG = "/home1/irteam/data-vol1/anaconda3/envs/hipad_cpp/bin/ffmpeg"
FONT = "/home1/irteam/data-vol1/tools/fonts_ttf/NotoSansKR-Regular.ttf"
FONTB = "/home1/irteam/data-vol1/tools/fonts_ttf/NotoSansKR-Bold.ttf"
SIM_HZ = 10      # 저장 프레임 간격: CARLA 20 Hz 의 2 tick 마다(파일 번호가 2 씩 증가)
OUT_FPS = 20
MAX_S = 28


def record(fold, route):
    for f in sorted(glob.glob(os.path.join(EV.format(f=fold), "ckpt", "n2", "*.json"))):
        for r in json.load(open(f))["_checkpoint"]["records"]:
            if r["route_id"] == f"RouteScenario_{route}_rep0":
                return r
    raise KeyError(route)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["A", "B"])
    ap.add_argument("--route", required=True)
    a = ap.parse_args()
    d = glob.glob(os.path.join(EV.format(f=a.fold), "save", f"*RouteScenario_{a.route}_rep0_*"))
    assert len(d) == 1, d
    d = d[0]
    parts = os.path.basename(d).split("_")
    town, scen = parts[5], parts[6]
    rec = record(a.fold, a.route)
    sc = rec["scores"]
    infr = [k for k, v in rec["infractions"].items() if v]
    imgs = sorted(glob.glob(os.path.join(d, "images", "*.jpg")))
    step = max(1, math.ceil(len(imgs) / (MAX_S * OUT_FPS)))
    speed = step * OUT_FPS / SIM_HZ
    fdir = os.path.join(WORK, f"b2d_frames_{a.fold}_{a.route}")
    shutil.rmtree(fdir, ignore_errors=True); os.makedirs(fdir)
    f1, f2, fb = ImageFont.truetype(FONTB, 26), ImageFont.truetype(FONT, 21), ImageFont.truetype(FONTB, 30)
    line1 = (f"Bench2Drive closed loop (Dev10 subset) | Route {a.route} {town} {scen} | teacher fold {a.fold}")
    line2 = (f"PseudoLanguage-VLA final (GRPO s0 EMA) |  DS {sc['score_composed']:.2f}  RC {sc['score_route']:.2f}  penalty {sc['score_penalty']:.2f}  "
             f"status {rec['status']}  | infractions: {', '.join(infr) if infr else 'none'}")
    sel = imgs[::step]
    for k, p in enumerate(sel):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        canvas = Image.new("RGB", (W, H + 84), (16, 38, 77))
        canvas.paste(im, (0, 84))
        dr = ImageDraw.Draw(canvas)
        dr.text((14, 8), line1, font=f1, fill=(255, 255, 255))
        dr.text((14, 46), line2, font=f2, fill=(220, 230, 245))
        t = int(os.path.basename(p)[:-4]) / 20.0
        dr.text((W - 330, 92), f"t = {t:6.1f} s  ({speed:g}x)", font=fb, fill=(255, 230, 0), stroke_width=2, stroke_fill=(0, 0, 0))
        canvas.save(os.path.join(fdir, f"{k:05d}.jpg"), quality=92)
    os.makedirs(OUTDIR, exist_ok=True)
    tag = "success" if rec["status"] == "Completed" and sc["score_composed"] >= 99.99 else "failure"
    out = os.path.join(OUTDIR, f"b2d_dev10_fold{a.fold}_route{a.route}_{scen}_{tag}.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(OUT_FPS), "-i", os.path.join(fdir, "%05d.jpg"),
                    "-vf", "scale=1600:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "slow",
                    "-movflags", "+faststart", out], check=True)
    poster = sel[len(sel) // 3]
    shutil.copy(os.path.join(fdir, f"{len(sel) // 3:05d}.jpg"), out.replace(".mp4", "_poster.jpg"))
    json.dump(dict(fold=a.fold, route=a.route, town=town, scenario=scen, status=rec["status"], scores=sc, infractions=infr,
                   n_saved_frames=len(imgs), step=step, playback_speed=speed, poster_source=poster,
                   source=d), open(out.replace(".mp4", ".json"), "w"), indent=1)
    print("->", out, len(sel), "frames", f"{len(sel) / OUT_FPS:.1f} s", f"{os.path.getsize(out) / 1e6:.1f} MB", f"{speed:g}x")


if __name__ == "__main__":
    main()
