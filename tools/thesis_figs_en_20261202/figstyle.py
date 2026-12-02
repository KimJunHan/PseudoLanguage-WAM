# 수정(2026-12-02): 영문·세리프·무채색 + pptx (사용자 지시)
#   12-02 22시대 사용자 규칙 갱신: 그림 안 모든 글자 = 본문 글꼴 Latin Modern Roman, 인쇄 크기 정확히 11 pt.
#   그림 폭 = 인쇄 폭(6.299 in = \linewidth, b2d_ability 는 4.409 in) → 배율 1, bbox_inches 미사용.
#   pptx 슬라이드 = 그림 크기(1 in : 1 in), 글꼴 Latin Modern Roman 11 pt, 색 = 회색 5 단계 + 강조 #1F4E79 1 개.
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.text import Text  # noqa: E402

THESIS = "/home1/irteam/data-vol1/src/HiP-AD/docs/thesis_overleaf/figures"
W_FULL = 6.299          # 160 mm = \linewidth
W_07 = 4.409            # 0.7 \linewidth
FS = 11
FONT = "Latin Modern Roman"
K, G1, G2, G3, G4, WH = "#000000", "#404040", "#808080", "#BFBFBF", "#E6E6E6", "#FFFFFF"
ACC = "#1F4E79"
GE = r"$\geq$"          # LM Roman 에 ≥ 글리프가 없어 수식(cm)으로

for f in glob.glob("/home1/irteam/data-vol1/tools/fonts_lm/lmroman10-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "cm", "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.title_fontsize": FS, "figure.titlesize": FS,
    "axes.edgecolor": K, "axes.linewidth": 0.6, "xtick.color": K, "ytick.color": K, "text.color": K,
    "axes.labelcolor": K, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "axes.titlepad": 3, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
})

# 막대 계열 양식: (채움, 빗금, 테두리)
STY = {
    "HiP-AD (paper)": (WH, "", K),
    "LiDAR token": (G3, "", K),
    "Radar token": (G2, "///", K),
    "Language final": (ACC, "", K),
    "Fold A": (G3, "", K),
    "Fold B": (G1, "", K),
    "Mean A/B": (ACC, "", K),
    "before fix": (G3, "", K),
    "final": (ACC, "", K),
}


def style_ax(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis="y", color=G4, lw=0.6)
        ax.set_axisbelow(True)
    ax.tick_params(labelsize=FS, length=3)


def font_report(fig, printed_w):
    """모든 보이는 Text 의 인쇄 pt = 지정 pt × 인쇄 폭 / 그림 폭. (min, max, n) 반환."""
    sc = printed_w / fig.get_figwidth()
    s = [t.get_fontsize() * sc for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    for ax in fig.axes:                                  # 표 칸 글자(findobj 에 안 잡힘)
        for tb in ax.tables:
            s += [c.get_text().get_fontsize() * sc for c in tb.get_celld().values() if c.get_text().get_text().strip()]
    return min(s), max(s), len(s)


def out_base(rel):
    return os.path.join(THESIS, rel)


def save(fig, rel, printed_w=W_FULL):
    lo, hi, n = font_report(fig, printed_w)
    b = out_base(rel)
    fig.savefig(b + ".pdf")
    fig.savefig(b + ".png", dpi=200)
    print(f"[{rel}] {fig.get_figwidth():.3f}x{fig.get_figheight():.3f} in, text n={n}, printed pt min={lo:.2f} max={hi:.2f}")
    return lo, hi


# ---------------------------------------------------------------- pptx
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION  # noqa: E402
from pptx.enum.dml import MSO_PATTERN  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt, Emu  # noqa: E402
from lxml import etree  # noqa: E402


def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


def new_pres(w, h):
    p = Presentation()
    p.slide_width, p.slide_height = Inches(w), Inches(h)
    s = p.slides.add_slide(p.slide_layouts[6])
    return p, s


def _font(run_font, size=FS, color=K, bold=False):
    run_font.name = FONT
    run_font.size = Pt(size)
    run_font.bold = bold
    run_font.color.rgb = rgb(color)
    # 동아시아/복합 글꼴 칸도 같은 이름으로
    rPr = run_font._element if hasattr(run_font, "_element") else None
    if rPr is not None:
        for tag in ("a:ea", "a:cs"):
            e = rPr.find(qn(tag))
            if e is None:
                e = etree.SubElement(rPr, qn(tag))
            e.set("typeface", FONT)


def text(slide, x, y, w, h, s, align="c", valign="m", color=K, rot=0, size=FS, bold=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[valign]
    for i, line in enumerate(s.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        r = para.add_run()
        r.text = line
        _font(r.font, size, color, bold)
    if rot:
        tb.rotation = rot
    return tb


def rect(slide, x, y, w, h, fill, hatch="", edge=K, lw=0.6):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    fill_fmt(sh.fill, fill, hatch)
    sh.line.color.rgb = rgb(edge)
    sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    return sh


def fill_fmt(f, fill, hatch=""):
    if hatch:
        f.patterned()
        f.pattern = MSO_PATTERN.WIDE_UPWARD_DIAGONAL if "/" in hatch else MSO_PATTERN.LIGHT_HORIZONTAL
        f.fore_color.rgb = rgb(K)
        f.back_color.rgb = rgb(fill)
    elif fill is None:
        f.background()
    else:
        f.solid()
        f.fore_color.rgb = rgb(fill)


def legend_row(slide, items, x0, y, swatch=0.16, gap=0.18, maxw=None, row_h=0.22):
    """items: [(label, (fill, hatch, edge))] 를 한 줄씩(넘치면 다음 줄) 사각 견본 + 글자로."""
    x = x0
    for lab, (fc, ht, ec) in items:
        tw = 0.075 * len(lab) + 0.05
        if maxw and x + swatch + 0.06 + tw > x0 + maxw:
            x = x0
            y += row_h
        rect(slide, x, y + (row_h - swatch) / 2, swatch, swatch, fc, ht, ec)
        text(slide, x + swatch + 0.06, y, tw, row_h, lab, align="l")
        x += swatch + 0.06 + tw + gap
    return y + row_h


def _numlit(vals):
    e = etree.SubElement(etree.Element("x"), qn("c:numLit"))
    etree.SubElement(e, qn("c:formatCode")).text = "General"
    etree.SubElement(e, qn("c:ptCount")).set("val", str(len(vals)))
    for i, v in enumerate(vals):
        pt = etree.SubElement(e, qn("c:pt"))
        pt.set("idx", str(i))
        etree.SubElement(pt, qn("c:v")).text = repr(float(v or 0.0))
    return e


def add_errbars(ser, plus, minus=None, direction="y"):
    """c:ser 에 사용자 지정 오차 막대(c:errBars)를 넣는다. plus/minus: 점마다 값."""
    minus = plus if minus is None else minus
    s = ser._element
    eb = etree.Element(qn("c:errBars"))
    etree.SubElement(eb, qn("c:errDir")).set("val", direction)
    etree.SubElement(eb, qn("c:errBarType")).set("val", "both")
    etree.SubElement(eb, qn("c:errValType")).set("val", "cust")
    etree.SubElement(eb, qn("c:noEndCap")).set("val", "0")
    p = etree.SubElement(eb, qn("c:plus")); p.append(_numlit(plus))
    m = etree.SubElement(eb, qn("c:minus")); m.append(_numlit(minus))
    sp = etree.SubElement(eb, qn("c:spPr"))
    ln = etree.SubElement(sp, qn("a:ln")); ln.set("w", "9525")
    sf = etree.SubElement(ln, qn("a:solidFill")); etree.SubElement(sf, qn("a:srgbClr")).set("val", "000000")
    anchor = s.find(qn("c:cat"))
    if anchor is None:
        anchor = s.find(qn("c:val"))
    anchor.addprevious(eb)


def bar_chart(slide, x, y, w, h, cats, series, title=None, ylim=None, ytick=None, numfmt="0.00",
              horizontal=False, gap=60, overlap=0, labels=False, label_fmt=None, cat_font=FS):
    """series: [(name, values, errs or None, (fill, hatch, edge))]. 범례는 그리지 않는다(공유 범례는 legend_row)."""
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals, _, _ in series:
        cd.add_series(name, [None if v is None else float(v) for v in vals])
    ct = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.name = FONT
    ch.font.size = Pt(FS)
    ch.font.color.rgb = rgb(K)
    ch.has_legend = False
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        for p in ch.chart_title.text_frame.paragraphs:
            for r in p.runs:
                _font(r.font)
    else:
        ch.has_title = False
        # 제목 자동 생성 끔
        atd = ch._chartSpace.chart.find(qn("c:autoTitleDeleted"))
        if atd is not None:
            atd.set("val", "1")
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = overlap
    for (name, vals, errs, (fc, ht, ec)), ser in zip(series, plot.series):
        fill_fmt(ser.format.fill, fc, ht)
        ser.format.line.color.rgb = rgb(ec)
        ser.format.line.width = Pt(0.6)
        ser.invert_if_negative = False
        if labels:
            ser.data_labels.show_value = True
            ser.data_labels.number_format = label_fmt or numfmt
            ser.data_labels.number_format_is_linked = False
            ser.data_labels.font.name = FONT
            ser.data_labels.font.size = Pt(FS)
            ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        if errs is not None and any(e for e in errs if e):
            add_errbars(ser, [e or 0 for e in errs])
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(G4)
    va.major_gridlines.format.line.width = Pt(0.6)
    va.tick_labels.font.name = FONT
    va.tick_labels.font.size = Pt(FS)
    va.tick_labels.number_format = numfmt
    va.tick_labels.number_format_is_linked = False
    va.format.line.color.rgb = rgb(K)
    if ylim:
        va.minimum_scale, va.maximum_scale = ylim
    if ytick:
        va.major_unit = ytick
    ca = ch.category_axis
    ca.tick_labels.font.name = FONT
    ca.tick_labels.font.size = Pt(cat_font)
    ca.format.line.color.rgb = rgb(K)
    ca.has_major_gridlines = False
    if horizontal:
        ca.reverse_order = True
    return ch


def pptx_save(p, rel):
    path = out_base(rel) + ".pptx"
    p.save(path)
    print("  pptx:", path)
    return path


def ax_box_in(fig, ax):
    """축 영역(그림 좌표) → 슬라이드 inch (x, y, w, h), y 는 위에서부터."""
    b = ax.get_position()
    W, H = fig.get_figwidth(), fig.get_figheight()
    return b.x0 * W, (1 - b.y1) * H, b.width * W, b.height * H
