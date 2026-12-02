"""신규(2026-12-01): 발표(20261201·국민대 양식) 14번 쪽 구조도의 청색 팔레트 판 — 사용자 지시 12-01 "원본 구조·라벨 그대로, 도형·화살표 색만".
  원본 tools/fig_architecture.py(v7) 사본. 바뀐 것: 색 상수만(남색 #0B2E59, 파랑 #1F5FA8, 하늘 #4A90D9, 연하늘 #DCE8F7, 회색)과
  발표에 쓰인 판에 없던 VLA 잔차 점선 경로 제외(발표 그림과 같은 구조 유지), 출력 경로(docs/figures/architecture_blue_20261201.*).
  구분: 기반 = 연한 채움 + 하늘 테두리, ours = 연하늘 채움 + 남색 굵은 테두리, 동결 VLM = 회색 채움 + 파랑 테두리, 캐시 = 회색 점선.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, ax = plt.subplots(figsize=(7.16, 2.75))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

BL_F, BL_E = "#EEF4FB", "#4A90D9"   # HiP-AD 기반(학습)
OR_F, OR_E = "#DCE8F7", "#0B2E59"   # ours(학습)
PU_F, PU_E = "#F2F4F7", "#1F5FA8"   # 동결 VLM
GR_F, GR_E = "#F5F5F5", "#8A8A8A"   # 오프라인 캐시
TXT, GEO, LANG = "#1C2733", "#4A6A8C", "#0B2E59"
Q_DET, Q_MAP, Q_PLAN = "#0B2E59", "#4A90D9", "#9DBDE6"
FS, FS2 = 8.0, 7.0                  # 모듈명 / 보조 글자


def box(x, y, w, h, label, fc=BL_F, ec=BL_E, lw=1.0, fs=FS, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25", fc=fc, ec=ec,
                                lw=lw, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
            color=TXT, linespacing=1.15, fontweight="bold" if bold else "normal")


def path(pts, color=GEO, lw=1.1, ls="-"):
    """직교 꺾은선 + 마지막 구간 화살촉."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, ls=ls,
            solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=9,
                                shrinkA=0, shrinkB=0))


# ── 입력 영상(nuScenes 6캠 중 3장 썸네일) ────────────────────────
# 수정(2026-12-01): 원본 nuScenes 썸네일 파일이 이 서버에 없어, 발표(11-25 판 14번 쪽)에 들어 있는 원본 그림의 썸네일 영역 픽셀을
#   그대로 옮겨 붙인다(같은 그림 크기·dpi·tight_layout → 같은 좌표 변환). 썸네일 영역 = 데이터 좌표 x 2.2–12.4, y 30.0–37.4.
THUMB = (2.2, 30.0, 12.4, 37.4)
ORIG_PX = (132, 73, 414, 280)   # 원본 그림에서 썸네일 묶음의 픽셀 영역(테두리 포함, 확인: 확대 렌더)
ax.text(7.3, 38.9, "6-view images", ha="center", va="center", fontsize=FS2, color=TXT)

# ── 위: 영상 인코딩 ─────────────────────────────────────────────
box(16.0, 30.5, 11.0, 6.0, "ResNet-50\n+ FPN")
box(31.0, 30.5, 11.0, 6.0, "multi-scale\nfeatures", fc="#F7F9FC")
path([(12.6, 33.5), (15.6, 33.5)])
path([(27.4, 33.5), (31.6, 33.5)])

# ── 가운데: 통합 디코더 ×6 ──────────────────────────────────────
ax.add_patch(FancyBboxPatch((17.0, 13.0), 61.5, 13.8, boxstyle="round,pad=0.3",
                            fc="#F7F9FC", ec="#B8C4D2", lw=0.9))
ax.text(18.0, 25.3, "unified decoder layer", fontsize=FS, color=TXT, va="center")
ax.text(77.6, 25.3, "×6", fontsize=FS + 1, color=TXT, va="center", ha="right", fontweight="bold")
Y, H = 15.0, 7.6
box(19.0, Y, 9.0, H, "temporal &\nself-attn", fs=FS2)  # 수정(2026-10-14): 코드 operation_order 의 temp_gnn+gnn(+inter_gnn) — 시간 뱅크 인스턴스를 키로 참조
box(31.0, Y, 11.0, H, "deformable\naggregation", fs=FS2)
box(45.0, Y, 6.0, H, "FFN")
box(54.0, Y, 11.5, H, "language\nfusion", fc=OR_F, ec=OR_E, lw=1.5, bold=True)
box(68.5, Y, 8.5, H, "split &\nrefine")
yc = Y + H / 2
for xa, xb in ((28.4, 30.6), (42.4, 44.6), (51.4, 53.6), (65.9, 68.1)):
    path([(xa, yc), (xb, yc)])
path([(36.5, 30.1), (36.5, Y + H + 0.4)])          # 특징 → 가변형 집약(수직)

# 쿼리 풀(좌) + 시간 뱅크
box(4.0, 16.0, 9.5, 6.4, "", fc="white", ec="#4B5866", lw=0.9)
ax.text(7.6, 20.6, "queries", ha="center", va="center", fontsize=FS, color=TXT)
for sx, sw, sc in ((0, 0.6, Q_DET), (0.6, 0.22, Q_MAP), (0.82, 0.18, Q_PLAN)):
    ax.add_patch(Rectangle((5.0 + sx * 7.5, 17.2), sw * 7.5, 1.5, fc=sc, ec="none"))
path([(13.9, yc), (18.6, yc)])
box(4.0, 8.6, 9.5, 4.6, "temporal\nbank", fc=GR_F, ec=GR_E, ls=(0, (3, 2)), fs=FS2)
path([(8.75, 13.6), (8.75, 15.6)], color="#6B7785")
path([(13.9, 10.9), (23.5, 10.9), (23.5, 14.6)], color="#6B7785")  # 수정(2026-10-14): 시간 뱅크 → temporal attention 키(2~6층)
# 수정(2026-10-12): 명령 조건 잘린 확산 — 3명령×16 k-평균 앵커를 t 로 오염시켜 계획 쿼리로(2단계)
box(3.4, 23.6, 10.7, 4.6, "cmd anchors\n3×16 + noise $t$", fc=OR_F, ec=OR_E, lw=1.3, fs=FS2)
path([(11.8, 23.2), (11.8, 18.9)], color=LANG)


# ── 오른쪽: 과제 헤드 ───────────────────────────────────────────
for yy, lab in ((27.0, "detection\n& tracking"), (19.0, "online map"), (11.0, "motion\n& planning")):  # 수정(2026-10-09): VLA 잔차 경로는 아래 점선
    box(84.0, yy - 2.6, 14.5, 5.2, lab)
path([(77.4, yc), (80.5, yc)])
ax.plot([80.5, 80.5], [11.0, 27.0], color=GEO, lw=1.1)
for yy in (27.0, 19.0, 11.0):
    path([(80.5, yy), (83.6, yy)])

# ── 아래: 언어 경로(오프라인, 학습 중 VLM 미실행) ────────────────
ax.plot([1.2, 1.2], [33.0, 4.2], color=LANG, lw=1.1)
ax.plot([1.2, 2.1], [33.0, 33.0], color=LANG, lw=1.1)
path([(1.2, 4.2), (15.6, 4.2)], color=LANG)
box(16.0, 1.4, 12.0, 5.6, "Qwen2-VL-2B\n(frozen)", fc=PU_F, ec=PU_E, lw=1.2)
box(31.5, 1.4, 12.5, 5.6, "VL tokens\n(offline cache)", fc=GR_F, ec=GR_E, ls=(0, (3, 2)), fs=FS2)
box(47.0, 1.4, 9.5, 5.6, "projector", fc=OR_F, ec=OR_E, lw=1.3)
path([(28.4, 4.2), (31.1, 4.2)], color=LANG)
path([(44.4, 4.2), (46.6, 4.2)], color=LANG)
path([(56.9, 4.2), (59.75, 4.2), (59.75, Y - 0.4)], color=LANG)
ax.text(60.6, 10.2, "K, V", fontsize=FS2, color=LANG, va="center", ha="left")

# ── 범례(우상단) ────────────────────────────────────────────────
items = (("HiP-AD base", BL_F, BL_E, "-"), ("ours (+1.32M)", OR_F, OR_E, "-"),
         ("frozen VLM", PU_F, PU_E, "-"), ("offline cache", GR_F, GR_E, (0, (3, 2))))
for k, (lab, fc, ec, ls) in enumerate(items):
    xx, yy = 46.0 + (k % 2) * 19.0, 37.4 - (k // 2) * 3.4
    ax.add_patch(Rectangle((xx, yy - 0.9), 2.6, 1.8, fc=fc, ec=ec, lw=1.0, linestyle=ls))
    ax.text(xx + 3.4, yy, lab, fontsize=FS2, color=TXT, va="center")
for k, (lab, c) in enumerate((("det 900", Q_DET), ("map 100", Q_MAP), ("plan/ego", Q_PLAN))):
    xx = 46.0 + k * 12.7
    ax.add_patch(Rectangle((xx, 29.6), 2.6, 1.3, fc=c, ec="none"))
    ax.text(xx + 3.4, 30.25, lab, fontsize=FS2, color=TXT, va="center")

fig.tight_layout(pad=0.15)
DPI = 400
fig.savefig("/home1/irteam/data-vol1/src/HiP-AD/docs/figures/architecture_blue_20261201.pdf")
fig.savefig("/home1/irteam/data-vol1/src/HiP-AD/docs/figures/architecture_blue_20261201.png", dpi=400)
# 썸네일 붙이기
import io
from PIL import Image
from pptx import Presentation
deck = Presentation("/home1/irteam/data-vol1/src/HiP-AD/docs/ppt/PseudoLanguage-VLA_thesis_presentation_20261125.pptx")
orig = None
for sh in [x for s_ in deck.slides for x in s_.shapes if x.shape_type == 13]:
    if sh.image.sha1.startswith("654daaabf9"):  # 14번 쪽 구조도(원본)
        orig = Image.open(io.BytesIO(sh.image.blob)).convert("RGB")
OUTP = "/home1/irteam/data-vol1/src/HiP-AD/docs/figures/architecture_blue_20261201.png"
new = Image.open(OUTP).convert("RGB")
(x0, y0), (x1, y1) = ax.transData.transform([(THUMB[0], THUMB[1]), (THUMB[2], THUMB[3])]) * DPI / fig.dpi
H = new.size[1]
box_px = (int(round(x0)), int(round(H - y1)), int(round(x1)), int(round(H - y0)))
new.paste(orig.crop(ORIG_PX).resize((box_px[2] - box_px[0], box_px[3] - box_px[1]), Image.LANCZOS), box_px[:2])
new.save(OUTP)
print("저장 완료", box_px)
