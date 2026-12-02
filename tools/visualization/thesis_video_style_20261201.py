# 신규(2026-12-01): 학위논문 발표용 씬별 성능평가 영상 공통 양식 — 사용자 지시("PPT 성능평가 영상은 모두 씬별 영상으로").
#   1920x1080 캔버스(PIL), 파랑 계열 팔레트(남색 #0B2E59 · 파랑 #1F5FA8 · 하늘 #4A90D9 · 옅은 하늘 #DCE8F7 · 회색),
#   NotoSansKR 글꼴, ffmpeg H.264(yuv420p, +faststart) 인코딩. 그리는 표시에는 빨강·주황·초록을 쓰지 않는다.
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
NAVY = "#0B2E59"
BLUE = "#1F5FA8"
SKY = "#4A90D9"
LSKY = "#DCE8F7"
G1, G2, G3, G4, G5 = "#2E3440", "#5B6573", "#8C96A3", "#C3CAD3", "#EEF1F5"
WHITE = "#FFFFFF"
FONT = "/home1/irteam/data-vol1/tools/fonts_ttf/NotoSansKR-Regular.ttf"
FONTB = "/home1/irteam/data-vol1/tools/fonts_ttf/NotoSansKR-Bold.ttf"
FFMPEG = "/home1/irteam/data-vol1/anaconda3/envs/hipad_cpp/bin/ffmpeg"
MODEL = "PseudoLanguage-VLA"
HEADER_H = 112

_fc = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONTB if bold else FONT, size)
    return _fc[k]


def canvas():
    return Image.new("RGB", (W, H), WHITE)


def header(im, title, subtitle, right_top="", right_bot=""):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, HEADER_H], fill=NAVY)
    d.rectangle([0, HEADER_H, W, HEADER_H + 4], fill=SKY)
    d.text((28, 14), title, font=font(34, True), fill=WHITE)
    d.text((28, 64), subtitle, font=font(22), fill=LSKY)
    if right_top:
        tw = d.textlength(right_top, font=font(30, True))
        d.text((W - 28 - tw, 16), right_top, font=font(30, True), fill=WHITE)
    if right_bot:
        tw = d.textlength(right_bot, font=font(22))
        d.text((W - 28 - tw, 66), right_bot, font=font(22), fill=LSKY)
    return d


def panel(d, box, title=None, fill=G5):
    d.rectangle(box, fill=fill, outline=G4, width=1)
    if title:
        d.rectangle([box[0], box[1], box[2], box[1] + 38], fill=BLUE)
        d.text((box[0] + 14, box[1] + 4), title, font=font(21, True), fill=WHITE)


def swatch_line(d, x, y, color, dash=False, width=5, length=46):
    if dash:
        for s in range(0, length, 12):
            d.line([x + s, y, x + min(s + 7, length), y], fill=color, width=width)
    else:
        d.line([x, y, x + length, y], fill=color, width=width)


def swatch_box(d, x, y, edge, fill=None, w=40, h=20, width=3):
    d.rectangle([x, y - h // 2, x + w, y + h // 2], outline=edge, fill=fill, width=width)


def legend(d, x, y, items, size=19, row=30, col_w=None):
    """items: (kind, color, label[, fill]) — kind in line|dash|box|dot|text."""
    for k, it in enumerate(items):
        kind, color, label = it[0], it[1], it[2]
        yy = y + k * row
        if kind == "line":
            swatch_line(d, x, yy + size // 2 + 2, color)
        elif kind == "dash":
            swatch_line(d, x, yy + size // 2 + 2, color, dash=True)
        elif kind == "thin":
            swatch_line(d, x, yy + size // 2 + 2, color, width=2)
        elif kind == "box":
            swatch_box(d, x + 3, yy + size // 2 + 2, color, fill=it[3] if len(it) > 3 else None)
        elif kind == "dot":
            d.ellipse([x + 16, yy + size // 2 - 6, x + 30, yy + size // 2 + 8], fill=color)
        d.text((x + 58, yy), label, font=font(size), fill=G1)


def progress(d, box, frac, label=""):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=G4)
    d.rectangle([x0, y0, x0 + int((x1 - x0) * max(0.0, min(1.0, frac))), y1], fill=SKY)
    if label:
        d.text((x0, y1 + 4), label, font=font(17), fill=G2)


def fit(img, w, h, bg=WHITE):
    """비율 유지 축소/확대 후 (w,h) 가운데 배치."""
    s = min(w / img.width, h / img.height)
    r = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (w, h), bg)
    out.paste(r, ((w - r.width) // 2, (h - r.height) // 2))
    return out


def encode(frame_dir, pattern, fps, out_mp4, crf=21):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = ["nice", "-n", "10", FFMPEG, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i",
           os.path.join(frame_dir, pattern), "-vf", "fps=30,scale=1920:1080,format=yuv420p", "-c:v", "libx264",
           "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", "-threads", "4",
           "-movflags", "+faststart", out_mp4]
    subprocess.run(cmd, check=True)
    dur = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", out_mp4], capture_output=True, text=True).stdout.strip()
    return float(dur) if dur else None
