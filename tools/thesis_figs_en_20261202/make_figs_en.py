# 수정(2026-12-02): 영문·세리프·무채색 + pptx (사용자 지시)
# 수정(2026-12-02 22:4x): 사용자 규칙 갱신 — 그림 속 모든 글자 = 본문 글꼴 Latin Modern Roman, 인쇄 크기 정확히 11 pt.
#   캔버스 폭 W = 6.299 in = 본문 \linewidth(160 mm) → 인쇄 배율 1.0, 모든 Text 는 fontsize=11 (검사 후 font_report_en.txt 에 기록).
#   색: 검정·흰색·회색(#000000 #404040 #808080 #BFBFBF #E6E6E6) + 강조 하나 #1F4E79(의미 있는 곳에만).
# 대상(학위논문 thesis_overleaf/figures/, 같은 경로에 덮어쓰기 + .png 미리보기 + 같은 이름 .pptx):
#   fusion.pdf                               (원 생성기 tools/fig_fusion.py; 논문판 PDF 내용(2369 토큰, F'=F+g⊙A) 기준으로 다시 그림)
#   teacher_pipeline_blue_20261201.pdf       (원 생성기 tools/fig_teacher_pipeline_blue_20261201.py)
#   navsim_select_pipeline_blue_20261201.pdf (원 생성기 tools/fig_navsim_select_pipeline_blue_20261201.py)
#   navsim_qual_switch.pdf                   (원 생성기 tools/navsim/vis_switch_qual.py; 지도 래스터·궤적은
#                                             qual_switch_extract_navsim.py(navsim env)가 먼저 results/thesis_figs_en_20261202/qual_switch 에 만든다)
#   원 생성기들은 수정하지 않는다. 수치는 원 그림과 같다.
# 방법: 그림을 인치 좌표(원점 왼쪽 위) 도형 목록으로 한 번 정의 → matplotlib(PDF/PNG) 와 python-pptx(도형·글상자·연결선) 로 같은 목록을 그린다.
#   (참고 구현: thesis_overleaf/figures/thesis_figs_20261202/make_figs.py 의 Fig/render_mpl/render_pptx 방식; 그 파일은 건드리지 않음)
# 실행: /home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python tools/thesis_figs_en_20261202/make_figs_en.py  (cwd = HiP-AD_refactor)
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.dml import MSO_LINE_DASH_STYLE  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

for _f in glob.glob("/home1/irteam/data-vol1/tools/fonts_lm/lmroman10-*.otf"):
    font_manager.fontManager.addfont(_f)
FONT = "Latin Modern Roman"
plt.rcParams.update({"font.family": FONT, "mathtext.fontset": "cm", "pdf.fonttype": 42, "axes.unicode_minus": False})

OUT = "/home1/irteam/data-vol1/src/HiP-AD/docs/thesis_overleaf/figures"
QUAL = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/thesis_figs_en_20261202/qual_switch"
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "font_report_en.txt")
W = 6.299          # 캔버스 폭 = 인쇄 폭(in)
PRINT_W = 6.299
FS = 11.0          # 모든 글자(pt)
LH = FS * 1.22 / 72  # 줄 간격(in)
BLACK, DARK, MID, LIGHT, PALE, WHITE = "#000000", "#404040", "#808080", "#BFBFBF", "#E6E6E6", "#FFFFFF"
ACC = "#1F4E79"


def _rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ------------------------------------------------------------------ 도형 목록
class Fig:
    def __init__(self, name, h):
        self.name, self.h, self.items = name, h, []

    def _add(self, kind, z, **d):
        self.items.append((kind, z, d))

    def box(self, x, y, w, h, lines, align="center", fc=WHITE, ec=DARK, lw=1.0, dash=False, badges=None, z=2):
        """lines: [(text, bold, color)], badges: 제목(첫 줄) 앞 원 번호 목록 ['2','3']."""
        self._add("box", z, x=x, y=y, w=w, h=h, lines=lines, align=align, fc=fc, ec=ec, lw=lw, dash=dash, badges=badges or [])

    def text(self, x, y, s, ha="center", bold=False, c=BLACK, z=5):
        self._add("text", z, x=x, y=y, s=s, ha=ha, bold=bold, c=c)

    def arrow(self, pts, c=DARK, lw=1.0, dash=False, head=True, z=3):
        self._add("arrow", z, pts=pts, c=c, lw=lw, dash=dash, head=head)

    def line(self, pts, c=DARK, lw=1.0, ls="-", z=3):
        self._add("line", z, pts=pts, c=c, lw=lw, ls=ls)

    def rect(self, x, y, w, h, fc=WHITE, ec=DARK, lw=0.8, dash=False, z=2):
        self._add("rect", z, x=x, y=y, w=w, h=h, fc=fc, ec=ec, lw=lw, dash=dash)

    def circle(self, cx, cy, r, s="", fc=WHITE, ec=DARK, lw=1.0, z=4):
        self._add("circle", z, cx=cx, cy=cy, r=r, s=s, fc=fc, ec=ec, lw=lw)

    def marker(self, shape, cx, cy, size, fc, ec, z=6):
        self._add("marker", z, shape=shape, cx=cx, cy=cy, size=size, fc=fc, ec=ec)

    def image(self, x, y, w, h, path, z=1):
        self._add("image", z, x=x, y=y, w=w, h=h, path=path)

    def ordered(self):
        return [(k, d) for k, z, d in sorted(self.items, key=lambda t: t[1])]


BADGE_R, BADGE_DX = 0.072, 0.165   # 원 번호: 상자 오른쪽 위 모서리, 제목 줄 높이


def _box_line_pos(d):
    """상자 안 각 줄의 (x, y, ha) — mpl·pptx 공통."""
    n = len(d["lines"])
    if d["align"] == "center":
        y0 = d["y"] + d["h"] / 2 - (n - 1) * LH / 2
        return [(d["x"] + d["w"] / 2, y0 + i * LH, "center") for i in range(n)]
    pad = 0.07
    y0 = d["y"] + pad + LH / 2
    return [(d["x"] + pad, y0 + i * LH, "left") for i in range(n)]


LS = {"-": "-", "--": (0, (4, 2.5)), ":": (0, (1, 1.6))}


# ------------------------------------------------------------------ matplotlib
def render_mpl(fig):
    f = plt.figure(figsize=(W, fig.h))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(fig.h, 0); ax.axis("off")
    texts = []  # (artist, 경계 상자 or None)

    def T(x, y, s, ha="center", bold=False, c=BLACK, bound=None, z=5):
        t = ax.text(x, y, s, ha=ha, va="center", fontsize=FS, color=c, weight="bold" if bold else "normal", zorder=z)
        texts.append((t, bound))
        return t

    for kind, d in fig.ordered():
        if kind == "box":
            ax.add_patch(FancyBboxPatch((d["x"], d["y"]), d["w"], d["h"], boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=d["fc"], ec=d["ec"], lw=d["lw"], ls=LS["--"] if d["dash"] else "-", zorder=2))
            pos = _box_line_pos(d)
            for (s, b, c), (x, y, ha) in zip(d["lines"], pos):
                T(x, y, s, ha=ha, bold=b, c=c, bound=d)
            if d["badges"]:
                y = pos[0][1]
                for k, g in enumerate(d["badges"]):
                    cx = d["x"] + d["w"] - 0.06 - BADGE_R - (len(d["badges"]) - 1 - k) * BADGE_DX
                    ax.add_patch(Circle((cx, y), BADGE_R, fc=WHITE, ec=d["lines"][0][2], lw=0.8, zorder=4))
                    T(cx, y + 0.004, g, c=d["lines"][0][2], z=5)
        elif kind == "text":
            T(d["x"], d["y"], d["s"], ha=d["ha"], bold=d["bold"], c=d["c"])
        elif kind in ("arrow", "line"):
            pts = d["pts"]
            ls = LS["--"] if d.get("dash") else LS[d.get("ls", "-")]
            if kind == "line" or not d["head"]:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=d["c"], lw=d["lw"], ls=ls, zorder=3,
                        solid_capstyle="butt", solid_joinstyle="round")
            else:
                if len(pts) > 2:
                    ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=d["c"], lw=d["lw"], ls=ls, zorder=3)
                ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9, color=d["c"], lw=d["lw"],
                                             ls=ls, shrinkA=0, shrinkB=0, zorder=3))
        elif kind == "rect":
            ax.add_patch(Rectangle((d["x"], d["y"]), d["w"], d["h"], fc=d["fc"], ec=d["ec"], lw=d["lw"],
                                   ls=LS["--"] if d["dash"] else "-", zorder=2 if d["fc"] != "none" else 7))
        elif kind == "circle":
            ax.add_patch(Circle((d["cx"], d["cy"]), d["r"], fc=d["fc"], ec=d["ec"], lw=d["lw"], zorder=4))
            if d["s"]:
                T(d["cx"], d["cy"], d["s"], z=5)
        elif kind == "marker":
            m = {"star": "*", "square": "s", "dot": "o"}[d["shape"]]
            ax.plot([d["cx"]], [d["cy"]], m, ms=d["size"] * 72, mfc=d["fc"], mec=d["ec"], mew=0.4, zorder=8)
        elif kind == "image":
            ax.imshow(plt.imread(d["path"]), extent=(d["x"], d["x"] + d["w"], d["y"] + d["h"], d["y"]), zorder=1,
                      interpolation="lanczos")
    ax.set_xlim(0, W); ax.set_ylim(fig.h, 0); ax.set_aspect("auto")
    f.canvas.draw()
    r = f.canvas.get_renderer()
    inv = ax.transData.inverted()
    probs, boxes = [], []
    for t, b in texts:
        bb = t.get_window_extent(renderer=r)
        (x0, y1), (x1, y0) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        boxes.append((t.get_text(), x0, y0, x1, y1))
        if b is not None and (x0 < b["x"] + 0.02 or x1 > b["x"] + b["w"] - 0.02 or y0 < b["y"] or y1 > b["y"] + b["h"]):
            probs.append(f"상자 넘침: '{t.get_text()}' [{x0:.2f},{x1:.2f}] vs box [{b['x']:.2f},{b['x'] + b['w']:.2f}]")
        if x0 < 0.0 or x1 > W or y0 < 0.0 or y1 > fig.h:
            probs.append(f"캔버스 밖: '{t.get_text()}'")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, c = boxes[i], boxes[j]
            if min(a[3], c[3]) - max(a[1], c[1]) > 0.005 and min(a[4], c[4]) - max(a[2], c[2]) > 0.005:
                probs.append(f"글자 겹침: '{a[0]}' / '{c[0]}'")
    sizes = sorted({round(t.get_fontsize() * PRINT_W / W, 3) for t in f.findobj(Text) if t.get_text().strip()})
    f.savefig(os.path.join(OUT, fig.name + ".pdf"))     # bbox_inches 를 쓰지 않는다(폭 = 인쇄 폭 유지)
    f.savefig(os.path.join(OUT, fig.name + ".png"), dpi=250)
    plt.close(f)
    ext = {b[0] + f"@{k}": b for k, b in enumerate(boxes)}
    return sizes, probs, boxes, ext


# ------------------------------------------------------------------ pptx
MATH = [(r"\odot", "⊙"), (r"\geq", "≥"), (r"\leq", "≤"), (r"\alpha", "α"), (r"\theta", "θ"), (r"\leftarrow", "←"),
        (r"\times", "×"), ("'", "′"), ("\\,", " ")]
CIRC = {str(i): chr(0x2460 + i - 1) for i in range(1, 10)}


def _runs(s):
    """'$..$' 구간은 기울임 + 기호 치환, 나머지는 그대로."""
    out = []
    for k, seg in enumerate(re.split(r"\$", s)):
        if not seg:
            continue
        if k % 2:
            for a, b in MATH:
                seg = seg.replace(a, b)
            seg = seg.replace("{", "").replace("}", "").replace("\\", "")
            out.append((seg, not all(ch in "⊙≥≤←×′ ,0123456789.+=-()/" for ch in seg)))
        else:
            out.append((seg, False))
    return out


def _fill_par(p, s, bold, color, align):
    p.alignment = align
    p.line_spacing = Pt(LH * 72)
    for seg, it in _runs(s):
        r = p.add_run(); r.text = seg
        r.font.size = Pt(FS); r.font.name = FONT; r.font.bold = bold; r.font.italic = it; r.font.color.rgb = _rgb(color)


def _zero_margin(tf):
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Emu(0))


def _line_fmt(ln, color, lw, ls="-"):
    ln.color.rgb = _rgb(color); ln.width = Pt(lw)
    if ls == "--":
        ln.dash_style = MSO_LINE_DASH_STYLE.DASH
    elif ls == ":":
        ln.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT


def _fill(sh, fc):
    if fc in ("none", None):
        sh.fill.background()
    else:
        sh.fill.solid(); sh.fill.fore_color.rgb = _rgb(fc)


def render_pptx(fig, ext_boxes):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(fig.h)   # 슬라이드 1 in = 인쇄 1 in
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    S = sl.shapes
    ext = list(ext_boxes)

    def take(s):  # mpl 이 측정한 글자 범위(인치)를 순서대로 가져온다
        for k, b in enumerate(ext):
            if b[0] == s:
                return ext.pop(k)
        return None

    def tbox(s, bold, color, ha):
        b = take(s)
        x0, y0, x1, y1 = b[1:]
        padw = 0.12
        tb = S.add_textbox(Inches(x0 - padw / 2), Inches((y0 + y1) / 2 - LH / 2), Inches(x1 - x0 + padw), Inches(LH))
        tf = tb.text_frame; tf.word_wrap = False; _zero_margin(tf); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        _fill_par(tf.paragraphs[0], s, bold, color, {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[ha])
        return tb

    def seg_conn(p0, p1, c, lw, ls, head):
        cn = S.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(p0[0]), Inches(p0[1]), Inches(p1[0]), Inches(p1[1]))
        _line_fmt(cn.line, c, lw, ls)
        if head:
            ln = cn.line._get_or_add_ln()
            ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "sm", "len": "sm"}))

    for kind, d in fig.ordered():
        if kind == "box":
            sh = S.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(d["x"]), Inches(d["y"]), Inches(d["w"]), Inches(d["h"]))
            sh.adjustments[0] = 0.05 / min(d["w"], d["h"])
            _fill(sh, d["fc"]); _line_fmt(sh.line, d["ec"], d["lw"], "--" if d["dash"] else "-")
            sh.shadow.inherit = False
            tf = sh.text_frame; tf.word_wrap = False; _zero_margin(tf)
            if d["align"] == "center":
                tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            else:
                tf.vertical_anchor = MSO_ANCHOR.TOP
                tf.margin_left = tf.margin_top = Inches(0.07)
            for i, (s, b, c) in enumerate(d["lines"]):
                take(s)
                if i == 0 and d["badges"]:
                    s = s + "  " + "".join(CIRC[g] for g in d["badges"])   # pptx: 원 번호는 제목 뒤 유니코드 문자
                    for g in d["badges"]:
                        take(g)
                _fill_par(tf.paragraphs[0] if i == 0 else tf.add_paragraph(), s, b, c,
                          PP_ALIGN.CENTER if d["align"] == "center" else PP_ALIGN.LEFT)
        elif kind == "text":
            tbox(d["s"], d["bold"], d["c"], d["ha"])
        elif kind in ("arrow", "line"):
            pts = d["pts"]
            ls = "--" if d.get("dash") else d.get("ls", "-")
            if kind == "line" and len(pts) > 2:
                ff = S.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]), scale=1.0)
                ff.add_line_segments([(Inches(x), Inches(y)) for x, y in pts[1:]], close=False)
                sh = ff.convert_to_shape(); sh.fill.background(); _line_fmt(sh.line, d["c"], d["lw"], ls)
                sh.shadow.inherit = False
            else:
                for k in range(len(pts) - 1):
                    seg_conn(pts[k], pts[k + 1], d["c"], d["lw"], ls, kind == "arrow" and d["head"] and k == len(pts) - 2)
        elif kind == "rect":
            sh = S.add_shape(MSO_SHAPE.RECTANGLE, Inches(d["x"]), Inches(d["y"]), Inches(d["w"]), Inches(d["h"]))
            _fill(sh, d["fc"]); _line_fmt(sh.line, d["ec"], d["lw"], "--" if d["dash"] else "-"); sh.shadow.inherit = False
        elif kind == "circle":
            sh = S.add_shape(MSO_SHAPE.OVAL, Inches(d["cx"] - d["r"]), Inches(d["cy"] - d["r"]), Inches(2 * d["r"]), Inches(2 * d["r"]))
            _fill(sh, d["fc"]); _line_fmt(sh.line, d["ec"], d["lw"]); sh.shadow.inherit = False
            if d["s"]:
                take(d["s"])
                tf = sh.text_frame; _zero_margin(tf); tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = False
                _fill_par(tf.paragraphs[0], d["s"], False, BLACK, PP_ALIGN.CENTER)
        elif kind == "marker":
            shp = {"star": MSO_SHAPE.STAR_5_POINT, "square": MSO_SHAPE.RECTANGLE, "dot": MSO_SHAPE.OVAL}[d["shape"]]
            sz = d["size"] if d["shape"] != "square" else d["size"] * 0.75
            sh = S.add_shape(shp, Inches(d["cx"] - sz / 2), Inches(d["cy"] - sz / 2), Inches(sz), Inches(sz))
            _fill(sh, d["fc"]); _line_fmt(sh.line, d["ec"], 0.4); sh.shadow.inherit = False
        elif kind == "image":
            S.add_picture(d["path"], Inches(d["x"]), Inches(d["y"]), Inches(d["w"]), Inches(d["h"]))
    prs.save(os.path.join(OUT, fig.name + ".pptx"))
    return ext  # 남은 것 = pptx 로 옮기지 못한 글자(비어 있어야 함)


# ================================================================== 그림 1: 융합
def fig_fusion():
    f = Fig("fusion", 3.1)
    yA = 0.95
    # 잔차 F
    f.arrow([(0.4, 0.80), (0.4, 0.32), (5.7, 0.32), (5.7, yA - 0.12)], c=DARK)
    f.text(3.0, 0.18, "residual $F$")
    # 쿼리 특징 F (과제 구간)
    for x0, x1, fc, tc, lab in ((0.1, 1.18, DARK, WHITE, "det"), (1.18, 1.58, MID, WHITE, "map"), (1.58, 1.9, LIGHT, BLACK, "p/e")):
        f.rect(x0, yA - 0.15, x1 - x0, 0.30, fc=fc, ec=fc, lw=0.5)
        f.text((x0 + x1) / 2, yA, lab, c=tc)
    f.rect(0.1, yA - 0.15, 1.8, 0.30, fc="none", ec=BLACK, lw=0.8)
    f.text(1.0, 1.28, "query features $F$ ($N$×256)")
    f.arrow([(1.9, yA), (3.0, yA)])
    f.text(2.45, yA - 0.14, "$Q$")
    f.box(3.0, 0.6, 1.2, 0.7, [("multi-head", False, BLACK), ("cross-attention", False, BLACK), ("(8 heads)", False, BLACK)], lw=1.2)
    f.arrow([(4.2, yA), (4.93, yA)])
    f.text(4.56, yA - 0.14, "$A$")
    f.circle(5.05, yA, 0.12, r"$\odot$")
    f.arrow([(5.17, yA), (5.58, yA)])
    f.circle(5.7, yA, 0.12, "+")
    f.arrow([(5.82, yA), (6.0, yA)])
    f.text(6.03, yA, "$F'$", ha="left")
    # 게이트 g: 6 계층 × 3 과제, 현재 계층 l 강조
    gx, gy, cw, rh = 4.51, 1.75, 0.36, 0.10
    for row in range(6):
        for col, c in enumerate((DARK, MID, LIGHT)):
            f.rect(gx + col * cw, gy + row * rh, cw, rh, fc=c if row == 2 else PALE, ec=WHITE, lw=0.5)
    f.rect(gx, gy, 3 * cw, 6 * rh, fc="none", ec=DARK, lw=0.8)
    f.rect(gx, gy + 2 * rh, 3 * cw, rh, fc="none", ec=BLACK, lw=1.5)
    f.text(4.45, gy + 2.5 * rh, "layer $l$", ha="right")
    for col, lab in enumerate(("det", "map", "p/e")):
        f.text(gx + (col + 0.5) * cw, 2.47, lab)
    f.text(5.05, 2.70, "gate $g$: 6×3×256, init 0")
    f.arrow([(5.05, gy - 0.03), (5.05, yA + 0.12)])
    f.text(5.13, 1.42, "$g$", ha="left")
    # 교사 경로(강조색): 영상·명령 → 교사 VLM → 은닉 토큰 H(캐시) → 사영기 → K, V
    yB = 2.05
    for k in range(6):
        f.rect(0.13 + (k % 3) * 0.19, 1.88 + (k // 3) * 0.19, 0.15, 0.15, fc=PALE, ec=DARK, lw=0.6)
    f.text(0.40, 2.38, "6 views")
    f.text(0.40, 2.56, "prev + cur")
    f.arrow([(0.69, yB), (0.78, yB)], c=ACC)
    f.box(0.78, 1.69, 1.32, 0.72, [("teacher VLM", True, ACC), ("Qwen2-VL-2B", False, BLACK), ("QA + LoRA SFT", False, BLACK)],
          ec=ACC, lw=1.5)
    f.box(1.02, 2.75, 0.84, 0.27, [("cmd + ego", False, BLACK)], ec=MID, lw=0.8)
    f.arrow([(1.44, 2.75), (1.44, 2.41)], c=MID)
    f.arrow([(2.10, yB), (2.24, yB)], c=ACC)
    hb0, hbw = 2.24, 0.60
    f.rect(hb0, yB - 0.13, hbw * 1832 / 2369, 0.26, fc=LIGHT, ec=LIGHT, lw=0.3)
    f.rect(hb0 + hbw * 1832 / 2369, yB - 0.13, hbw * 537 / 2369, 0.26, fc=DARK, ec=DARK, lw=0.3)
    f.rect(hb0, yB - 0.13, hbw, 0.26, fc="none", ec=ACC, lw=1.0, dash=True)
    f.text(hb0 + hbw / 2, 1.80, "$H$ (cache)")
    f.text(hb0 + hbw / 2, 2.31, "2369×1536")
    f.arrow([(hb0 + hbw, yB), (2.98, yB)], c=ACC)
    f.box(2.98, 1.69, 1.02, 0.72, [("projector", True, ACC), ("2-layer MLP", False, BLACK), ("+ LayerNorm", False, BLACK)],
          ec=ACC, lw=1.5)
    f.arrow([(3.5, 1.69), (3.5, 1.30)], c=ACC)
    f.text(3.57, 1.50, "$K, V$", ha="left", c=ACC)
    return f


# ================================================================== 그림 2: 교사 9 단계
W5 = (W - 0.06 - 4 * 0.1) / 5            # 5 칸 상자 폭
X5 = [0.03 + i * (W5 + 0.1) for i in range(5)]


def fig_teacher():
    f = Fig("teacher_pipeline_blue_20261201", 3.62)
    w, xs = W5, X5

    def row(y, h, specs):
        for i, (badges, title, lines, ec, lw, dash) in enumerate(specs):
            tc = ACC if ec == ACC else BLACK
            f.box(xs[i], y, w, h, [(title, True, tc)] + [(s, False, BLACK) for s in lines], align="left", ec=ec, lw=lw,
                  dash=dash, badges=badges)
            if i < 4:
                f.arrow([(xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2)], c=DARK)

    f.text(0.03, 0.13, "Teacher inference and cache (frozen merged teacher, before the student)", ha="left", bold=True)
    row(0.28, 1.32, [
        (["1"], "Input", ["12 images", "(6 views ×", "2 frames)", "+ text prompt", "(cmd, ego)"], DARK, 1.0, False),
        (["2", "3"], "ViT", ["vision encoder", "32 layers", "d = 1280", "2×2 merge", "1,080 tokens"], DARK, 1.0, False),
        (["2", "3"], "Decoder", ["Qwen2 LLM", "28 layers", "d = 1536", "GQA, M-RoPE", "causal"], DARK, 1.0, False),
        (["6"], "Answer", ["greedy", "fixed grammar", "547 tokens", "→ text (audit)"], DARK, 1.0, False),
        ([], "Token cache", ["layer 18, bf16", "1536-d", "2,369 tokens", ".pt / sample"], ACC, 1.8, False),
    ])
    f.text(0.03, 1.86, "Teacher training (4: public Qwen2-VL release)", ha="left", bold=True)
    row(2.02, 1.32 + 0.24, [
        (["4", "7"], "Weights", ["pre-trained", "Qwen2-VL-2B-", "Instruct", "+2,093 tokens", "fp32 tuning"], MID, 1.0, True),
        (["1"], "QA data", ["geometry QA", "from GT boxes,", "map, ego path", "2 folds (A / B)", "350 scenes", "each"], DARK, 1.0, False),
        (["5", "8"], "SFT", ["public QA →", "LoRA $r$ = 16", r"$\alpha$ = 32", "lr 2e-4", "2 epochs"], DARK, 1.0, False),
        (["9"], "Objective", ["next-token CE", "answer tokens", "only; prompt,", "image masked"], DARK, 1.0, False),
        (["6"], "Evaluate", ["merge LoRA", "held-out loss", "0.481 / 0.494", "0 parse fails"], DARK, 1.0, False),
    ])
    xc = xs[4] + w / 2
    f.arrow([(xc, 2.02), (xc, 1.60)], c=ACC, dash=True, lw=1.2)
    f.text(xc - 0.08, 1.86, "fold-out teacher", ha="right", c=ACC)
    return f


# ================================================================== 그림 3: NAVSIM 선택 4 단계
def fig_select():
    f = Fig("navsim_select_pipeline_blue_20261201", 2.5)
    w, xs = W5, X5
    f.text(0.03, 0.13, "Inference-time selection (CPU); all selectors fitted on navtrain only; 3-seed mean", ha="left")
    stages = [
        (["Planner"], ["safety-weighted", "GRPO,", "16 candidates", "+ model top-1"], "88.12", "30.25"),
        (["(1) Safety", "filter"], ["NC/DAC/TTC", "risk heads;", r"if risk $\geq$ 0.2,", "safer mode"], "89.03", "31.41"),
        (["(2) Comfort", "consistency"], ["min. predicted", "two-frame", "comfort failure", "vs. prev. pick"], "89.16", "32.61"),
        (["(3) Learned", "switch"], ["regress EPDMS", "gain per", "candidate;", "switch if > 0.01"], "90.60", "35.35"),
        (["(4) Agent-", "geom. switch"], ["student agents", "vs. candidate:", "13 clearance", "features"], "91.08", "36.03"),
    ]
    for i, (title, lines, v, vh) in enumerate(stages):
        f.box(xs[i], 0.28, w, 1.42, [(t, True, BLACK) for t in title] + [(s, False, BLACK) for s in lines],
              ec=DARK, lw=1.4 if i == 4 else 1.0, dash=(i == 4))
        f.text(xs[i] + w / 2, 1.88, f"navtest {v}", bold=(i == 4))
        f.text(xs[i] + w / 2, 2.07, f"navhard {vh}", bold=(i == 4))
        if i < 4:
            f.arrow([(xs[i] + w, 0.99), (xs[i + 1], 0.99)])
    f.text(0.03, 2.35, "(4) is a selection-stage fix, not a language contribution (teacher-answer feature share +0.04).", ha="left")
    return f


# ================================================================== 그림 4: NAVSIM 교체 판정기 정성 예
def _clip(pts, x0, y0, x1, y1):
    """다각선을 사각형으로 자른다(Liang–Barsky) → 다각선 목록."""
    out, cur = [], []
    for (ax_, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax_, by - ay
        t0, t1, ok = 0.0, 1.0, True
        for p, q in ((-dx, ax_ - x0), (dx, x1 - ax_), (-dy, ay - y0), (dy, y1 - ay)):
            if abs(p) < 1e-12:
                if q < 0:
                    ok = False
            else:
                t = q / p
                if p < 0:
                    t0 = max(t0, t)
                else:
                    t1 = min(t1, t)
        if not ok or t0 > t1:
            if len(cur) > 1:
                out.append(cur)
            cur = []
            continue
        a2, b2 = (ax_ + t0 * dx, ay + t0 * dy), (ax_ + t1 * dx, ay + t1 * dy)
        if not cur or abs(cur[-1][0] - a2[0]) > 1e-9 or abs(cur[-1][1] - a2[1]) > 1e-9:
            if len(cur) > 1:
                out.append(cur)
            cur = [a2]
        cur.append(b2)
        if t1 < 1.0:
            out.append(cur); cur = []
    if len(cur) > 1:
        out.append(cur)
    return out


def _fmt(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if v not in (0.0, 1.0) else f"{int(v)}")


def fig_qual():
    meta = json.load(open(os.path.join(QUAL, "meta.json")))
    f = Fig("navsim_qual_switch", 4.16)
    pw, gapx, x0p, py = 1.45, 0.1, 0.1, 0.70
    ph = pw * 1.25 / 1.2
    # 범례
    leg = [(0.10, 0.13, "cand"), (1.60, 0.13, "before"), (4.22, 0.13, "final"), (0.10, 0.33, "human"), (1.60, 0.33, "top1")]
    labels = {"cand": "16 candidates", "before": "before switch (filter + comfort)", "final": "final (after switch)",
              "human": "human", "top1": "model top-1 (if different)"}
    for x, y, k in leg:
        seg = [(x, y), (x + 0.3, y)]
        if k == "cand":
            f.line(seg, c=MID, lw=0.7)
        elif k == "before":
            f.line(seg, c=DARK, lw=1.6); f.marker("square", x + 0.3, y, 0.055, DARK, DARK)
        elif k == "final":
            f.line(seg, c=ACC, lw=1.8); f.marker("star", x + 0.3, y, 0.11, ACC, ACC)
        elif k == "human":
            f.line(seg, c=BLACK, lw=1.1, ls="--")
        else:
            f.line(seg, c=DARK, lw=1.0, ls=":")
        f.text(x + 0.43, y, labels[k], ha="left")
    for j, e in enumerate(meta["examples"]):
        px = x0p + j * (pw + gapx)
        tr = np.load(os.path.join(QUAL, f"traj_{e['panel']}.npz"))
        poses, human = tr["poses16"], tr["human"]
        L = e["L"]
        xl0, xl1 = e["xlim"]
        yl0, yl1 = e["ylim"]

        def P(arr):
            return [(px + (xl0 - p[1]) / (xl0 - xl1) * pw, py + (yl1 - p[0]) / (yl1 - yl0) * ph) for p in arr]

        def draw(arr, **kw):
            for part in _clip(P(arr), px, py, px + pw, py + ph):
                f.line(part, **kw)

        f.image(px, py, pw, ph, e["map_png"])
        for c in range(16):
            draw(poses[c], c=MID, lw=0.6, z=3)
            u, v = P(poses[c][-1:])[0]
            if px <= u <= px + pw and py <= v <= py + ph:
                f.marker("dot", u, v, 0.03, MID, MID, z=3)
        draw(human, c=BLACK, lw=1.1, ls="--", z=6)
        i_sel, i_old, i_new = e["cand_model_top1"], e["cand_before"], e["cand_final"]
        if i_sel not in (i_old, i_new):
            draw(poses[i_sel], c=DARK, lw=1.0, ls=":", z=4)
        draw(poses[i_old], c=DARK, lw=1.6, z=4)
        draw(poses[i_new], c=ACC, lw=1.8, z=5)
        u, v = P(poses[i_old][-1:])[0]; f.marker("square", u, v, 0.055, DARK, DARK, z=7)
        u, v = P(poses[i_new][-1:])[0]; f.marker("star", u, v, 0.11, ACC, ACC, z=8)
        f.rect(px, py, pw, ph, fc="none", ec=DARK, lw=0.8, z=9)
        f.text(px + pw / 2, 0.57, f"({e['panel']}) {e['kind']}, {e['gain']:+.0f}".replace("-", "−"))
        for r, k in enumerate(["NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC", "EPDMS"]):
            ov, nv = e["before"][k], e["after"][k]
            same = (np.isnan(ov) and np.isnan(nv)) or (abs(ov - nv) < 1e-9)
            y = py + ph + 0.17 + r * LH
            f.text(px + 0.06, y, k, ha="left", bold=not same)
            f.text(px + 0.78, y, f"{_fmt(ov)} → {_fmt(nv)}", ha="left", bold=not same)
    return f


def main():
    rep = []
    for mk in (fig_fusion, fig_teacher, fig_select, fig_qual):
        fig = mk()
        sizes, probs, boxes, _ = render_mpl(fig)
        left = render_pptx(fig, boxes)
        line = (f"{fig.name}: canvas {W:.3f} x {fig.h:.2f} in, print scale {PRINT_W / W:.3f}, printed text pt = {sizes}, "
                f"n_text = {len(boxes)}, problems = {len(probs)}, pptx_unplaced_text = {len(left)}")
        rep.append(line); print(line)
        for p in probs + [f"pptx 미배치: {b[0]}" for b in left]:
            rep.append("  " + p); print("  " + p)
    open(REPORT, "w").write("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
