"""발표 자료: report/presnetation_format.pptx 양식(남색·파랑) → report/kookmin_hdmap_rl_presentation.pptx
양식 슬라이드를 복제한 골격(ppt_build/skel.pptx: 표지, 목차, 본문 16장(1단 A / 2단 B), Q&A, 감사)에 내용을 채운다.
수치는 sonata/hdmap/paper/stats*.json 에서 읽는다 (fig10_scenarios.py, _grade_stats.py 를 먼저 돌려 둘 것).
  python3 report/make_ppt.py"""
import csv, glob, re, copy, json, os
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

R = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(R, "../sonata/hdmap/paper"); FIG = PAPER + "/figs"
SC = json.load(open(PAPER + "/stats_scen.json")); GR = json.load(open(PAPER + "/stats_grade.json")); ST = json.load(open(PAPER + "/stats.json"))
CA = json.load(open(PAPER + "/stats_carla.json")); CT = json.load(open(PAPER + "/stats_ctrl.json"))   # make_stats_ctrl.py
NAVY, BLUE, LBLUE, PALE, INK, GREY = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x5C, 0x9A), RGBColor(0xC9, 0xD8, 0xEE), RGBColor(0xEE, 0xF3, 0xFA), RGBColor(0x22, 0x2A, 0x35), RGBColor(0x5A, 0x64, 0x70)
KO, MATH = "맑은 고딕", "Cambria Math"
NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main", "p": "http://schemas.openxmlformats.org/presentationml/2006/main"}

prs = Presentation(os.path.join(R, "ppt_build/skel4.pptx")); _ALL = list(prs.slides)
_RNS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def clone(src, before):
    """양식 슬라이드 src(채우기 전)를 복제해 슬라이드 before 앞에 끼움 (그림 관계 rId 는 새로 연결)"""
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes): shp._element.getparent().remove(shp._element)
    rmap = {}
    for rid, rel in src.part.rels.items():
        if rel.reltype.endswith(("/slideLayout", "/notesSlide")): continue
        rmap[rid] = new.part.relate_to(rel._target, rel.reltype)
    tree = new.shapes._spTree
    for el in src.shapes._spTree:
        if el.tag.endswith(("}nvGrpSpPr", "}grpSpPr")): continue
        e = copy.deepcopy(el)
        for node in e.iter():
            for k, v in list(node.attrib.items()):
                if k.startswith(f"{{{_RNS}}}") and v in rmap: node.set(k, rmap[v])
        tree.append(e)
    lst = prs.slides._sldIdLst; ids = list(lst); me = ids[-1]
    lst.remove(me); lst.insert(ids.index([i for i in ids if prs.part.related_part(i.rId) is before.part][0]), me)
    return new


# 12-07 추가 슬라이드: 결론(_ALL[26]) 앞에 dense(1단), 추종 제어(2단, 결론 양식 복제), WAM 폐루프(1단)
_EXTRA = {"dense": clone(_ALL[25], _ALL[26]), "trk": clone(_ALL[26], _ALL[26]), "wam": clone(_ALL[25], _ALL[26]), "safe": clone(_ALL[26], _ALL[26]), "light": clone(_ALL[26], _ALL[26]), "light2": clone(_ALL[26], _ALL[26])}
# skel2 = skel + 영상 슬라이드 3 장(4: 데이터셋, 13: 시나리오, 18: 교착). S 는 기존 순서 그대로
NEW = {"data": _ALL[3], "scen": _ALL[12], "post": _ALL[17], "carla": _ALL[20], "cat": _ALL[21], "p12": _ALL[22], "p34": _ALL[23], "park": _ALL[24], "hyb": _ALL[25]}
S = [x for i, x in enumerate(_ALL) if i not in (3, 12, 17, 20, 21, 22, 23, 24, 25)]
VID = os.path.join(R, "videos"); STATIC = os.environ.get("PPT_STATIC") == "1"   # 1 = 영상 대신 표지 그림 (PDF 변환용)


def video(slide, name, x, y, w, h):
    """16:9 영상을 (x, y, w, h) 안에 맞춰 넣음, 표지 = videos/posters/<name>.jpg (클릭하면 재생, PDF 에선 표지만)"""
    W_, H_ = (w, w * 9 / 16) if w * 9 / 16 <= h else (h * 16 / 9, h)
    if STATIC: return image(slide, f"{VID}/posters/{name}.jpg", x, y, w, h)
    return slide.shapes.add_movie(f"{VID}/{name}.mp4", Inches(x + (w - W_) / 2), Inches(y + (h - H_) / 2), Inches(W_), Inches(H_),
                                  poster_frame_image=f"{VID}/posters/{name}.jpg", mime_type="video/mp4")


# ------------------------------------------------------------------ 양식 도형 글 바꾸기 (첫 문단·첫 런 서식 유지)
def sps(slide, name):
    return slide._element.xpath(f'.//p:sp[p:nvSpPr/p:cNvPr/@name="{name}"]')


def set_lines(sp, lines, size=None, bold=None):
    tx = sp.find("p:txBody", NS); ps = tx.findall("a:p", NS)
    p0 = ps[0]; ppr = p0.find("a:pPr", NS)
    runs = tx.findall(".//a:r", NS); r0 = max(runs, key=lambda r: len(r.findtext("a:t", "", NS))) if runs else None
    rpr = r0.find("a:rPr", NS) if r0 is not None else None
    if rpr is None: rpr = etree.SubElement(etree.Element("dummy"), f"{{{NS['a']}}}rPr")
    for p in ps: tx.remove(p)
    for ln in lines:
        p = etree.SubElement(tx, f"{{{NS['a']}}}p")
        if ppr is not None: p.append(copy.deepcopy(ppr))
        r = etree.SubElement(p, f"{{{NS['a']}}}r"); rp = copy.deepcopy(rpr)
        if size: rp.set("sz", str(int(size * 100)))
        if bold is not None: rp.set("b", "1" if bold else "0")
        r.append(rp); t = etree.SubElement(r, f"{{{NS['a']}}}t"); t.text = ln


def frame(slide, title, section, bullets, panels):
    """양식 본문 슬라이드: 위 제목, 섹션 알약, 요약 글머리 2줄, 패널 제목(1 또는 2)"""
    for sp in sps(slide, "제목 1"): set_lines(sp, [title])
    for sp in sps(slide, "TextBox 5"): set_lines(sp, [section])
    for sp in sps(slide, "TextBox 56"): set_lines(sp, [b for b in bullets if b], size=12.5)
    for sp, t in zip(sps(slide, "AutoShape 7"), panels): set_lines(sp, [t])


# ------------------------------------------------------------------ 새 도형
def text(slide, x, y, w, h, lines, size=12, color=INK, fill=None, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT, gap=3):
    """lines: 문자열 또는 (문자열, 형식). 형식: 'm' 수식(Cambria Math), 'b' 굵게, 'h' 소제목(남색 굵게), 'c' 캡션"""
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if fill else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill: shp.fill.solid(); shp.fill.fore_color.rgb = fill; shp.adjustments[0] = 0.06
    else: shp.fill.background()
    shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right"): setattr(tf, m, Inches(0.1))
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    for i, ln in enumerate(lines):
        s, k = (ln, "") if isinstance(ln, str) else ln
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; p.space_after = Pt(gap)
        r = p.add_run(); r.text = s; f = r.font
        f.size = Pt(size + (1 if k == "h" else 0) - (1.0 if k == "c" else 0)); f.name = MATH if k == "m" else KO
        f.bold = k in ("b", "h"); f.color.rgb = NAVY if k == "h" else (GREY if k == "c" else color)
        if k == "m":
            rpr = r._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs"):
                e = rpr.find(tag, NS)
                if e is None: e = etree.SubElement(rpr, f"{{{NS['a']}}}{tag[2:]}")
                e.set("typeface", MATH)
    return shp


def image(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size; s = min(w / iw, h / ih); W, H = iw * s, ih * s
    return slide.shapes.add_picture(path, Inches(x + (w - W) / 2), Inches(y + (h - H) / 2), Inches(W), Inches(H))


def table(slide, rows, x, y, w, colw=None, size=10.5, rowh=0.27, hl_col=None):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    if colw:
        tot = sum(colw)
        for j, c in enumerate(colw): t.columns[j].width = Inches(w * c / tot)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v); c.margin_left = c.margin_right = Inches(0.05); c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LBLUE if (hl_col is not None and j == hl_col) else (PALE if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF)))
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(size); r.font.name = KO; r.font.bold = i == 0 or (hl_col is not None and j == hl_col)
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
    return t


# 패널 안쪽 영역 (양식 둥근 사각형 기준)
A = (0.85, 2.42, 11.65, 4.75)                     # 1단 패널
BL, BR = (0.55, 2.82, 5.45, 4.05), (6.5, 2.82, 6.2, 4.05)   # 2단 패널 왼·오른


# ================================================================== 1. 표지
s = S[0]
for sp in sps(s, "직사각형 3"): set_lines(sp, ["캠퍼스 주행 데이터 기반 HD Map 구축과", "잔차 강화학습 기반 돌발 시나리오 대응"])
for sp in sps(s, "Rectangle 18"): set_lines(sp, ["2026년 12월", "국민대학교", "VILab"])
s.notes_slide.notes_text_frame.text = "국민대 캠퍼스 주행 bag 하나로 HD 지도를 만들고, 그 지도의 CARLA 3D 월드에서 돌발 시나리오용 잔차 강화학습을 개발한 과정을 발표합니다."

# ================================================================== 2. 목차
s = S[1]
for sp in sps(s, "텍스트 개체 틀 1"): set_lines(sp, ["HD Map 구축 파이프라인 (S1–S7)", "3D 높이와 경사도 측정", "잔차 강화학습과 돌발 시나리오", "CARLA 검증 · 전체 시나리오 · 성능 개선(dense)", "WAM 궤적 추종 제어와 B2D 폐루프"])
s.notes_slide.notes_text_frame.text = "지도 구축, 경사도 측정, 강화학습 시나리오, CARLA 검증, 졸업 논문 WAM 모델의 궤적 추종 제어, 결론 순서로 설명합니다."

# ================================================================== 3. 파이프라인 (A)
s = S[2]
frame(s, "Ⅰ. HD Map 구축 ─ 전체 파이프라인", "HD Map 구축",
      ["Sonata DN8 시험 차량 ROS 2 bag 1개(53 GB, 1,946 s, 야간·우천)와 공개 정사영상만으로 사람의 수작업 라벨 없이 HD 지도를 생성",
       "센서: VLP-32C LiDAR, 360° 카메라 6대, RTK-INS, CAN  ·  좌표: EPSG:5186 / 로컬 LocalCartesianUTM (광장 원점)"],
      ["S1 → S7 처리 흐름"])
image(s, FIG + "/fig1_pipeline.png", A[0], A[1], A[2], 2.9)
table(s, [["단계", "입력", "방법", "출력"],
          ["S1–S2 기하", "LiDAR·IMU·RTK", "GLIM SLAM + Umeyama SE(3)", "정합 점군·궤적"],
          ["S3–S4 의미", "점군·영상 4,890장", "Patchwork++ · Mask2Former(Swin-L)", "3D 라벨·BEV 도로 득표"],
          ["S5–S7 지도", "라벨·득표·정사영상", "형태학 연산·제약 경계 보정", "GPKG·Lanelet2·B2D map·CARLA"]],
      A[0] + 0.6, A[1] + 3.0, A[2] - 1.2, colw=[1.2, 1.6, 2.6, 2.4], size=12.5)

# ================================================================== 4. SLAM·정합 (B)
s = S[3]; al = ST["slam"]["align"]; sl = ST["slam"]
frame(s, "Ⅰ. HD Map 구축 ─ S1–S2 LiDAR-IMU SLAM과 좌표 정합", "HD Map 구축",
      [f"GLIM LiDAR-IMU SLAM(GNSS 사전정보): {sl['frames']:,} 프레임, 서브맵 840개 → RTK 고정해 {al['n_pairs']:,} 쌍으로 SE(3) 정합",
       f"정합 RMSE {al['rmse']:.3f} m (수평 {al['rmse_xy']:.3f}, 수직 {al['rmse_z']:.3f}), RTK 대비 지상 RMSE {sl['rmse']:.3f} m · 지하(RTK 끊김 > 3 s) {sl['underground_frac'] * 100:.0f} % 자동 분리"],
      ["영상: 스캔 누적으로 지도 생성", "Umeyama 정합: 최소제곱 닫힌 해"])
video(s, "v3_slam_map_build", *BL)   # 영상: 스캔 누적으로 지도가 만들어지는 과정 (정합 오차 그래프는 보고서 PDF 그림 2)
text(s, *BR, [
    ("문제", "h"), ("min_{R∈SO(3), t}  (1/n) Σᵢ ‖ yᵢ − (R xᵢ + t) ‖²", "m"),
    ("① t 에 대한 미분 = 0", "b"), ("t* = μ_y − R μ_x   (중심 맞춤)", "m"),
    ("② 중심화 x̃ᵢ = xᵢ − μ_x, ỹᵢ = yᵢ − μ_y 를 넣으면", "b"),
    ("min ‖ỹ − R x̃‖²  ⇔  max_R tr(Rᵀ Σ_xy),   Σ_xy = (1/n) Σᵢ ỹᵢ x̃ᵢᵀ = U D Vᵀ", "m"),
    ("③ Z = Uᵀ R V 는 직교 → tr(Rᵀ U D V ᵀ) = tr(D Zᵀ) ≤ Σ dᵢ (von Neumann)", "b"),
    ("R* = U · diag(1, 1, det(U Vᵀ)) · Vᵀ    (반사 방지: det R = +1)", "m"),
    ("등호는 Z = I(또는 마지막 축 부호만 반전)일 때 → 전역 최적해가 SVD 한 번으로 결정됨 □", "c"),
], size=13.5)

# ================================================================== 5. 라벨·분할 (B)
s = S[4]
frame(s, "Ⅰ. HD Map 구축 ─ S3 3D 자동 라벨, S4 RGB 의미 분할·BEV 투표", "HD Map 구축",
      ["S3: Patchwork++ 지면 분리 → 반사강도·높이 규칙으로 5개 클래스 → 0.05 m voxel 다수결 (65.0 M voxel)",
       "S4: Mask2Former(Mapillary Vistas) 4,890장 분할 → 0.2 m 지면 셀 투영, 가림 셀 제외 → 셀 719,822개 도로 득표율"],
      ["3D 자동 라벨 규칙", "영상: RGB 분할 → BEV 도로 투표"])
image(s, FIG + "/fig4_labels.png", BL[0], BL[1], BL[2], 2.25)
text(s, BL[0], BL[1] + 2.3, BL[2], 1.75, [
    ("노면표시: I > median_k(I) + 3·MAD_k   (k = 2 m 거리 구간)", "m"),
    ("높이 h = z − z_ground:  h < 0.5 저물체 · 0.5–3 물체 · > 3 m 구조물", "m"),
    ("voxel 클래스  ĉ = argmax_c Σᵢ 1[cᵢ = c]   (누적 스캔 다수결)", "m"),
    ("MAD 는 붕괴점 50 % 의 강건 척도 → 링 패턴·반사 잡음에 둔감", "c")], size=12.5)
video(s, "v2_rgb_seg", BR[0], BR[1], BR[2], 2.25)
text(s, BR[0], BR[1] + 2.3, BR[2], 1.75, [
    ("셀 j 를 영상 k 에 투영: (u, v, d) = π(K_k T_k⁻¹ p_j)", "m"),
    ("가림 제외: d > D_k(u, v) + ε 이면 표 무효 (높이 ≥ 0.5 m 물체로 깊이 버퍼 D_k)", "m"),
    ("도로 득표율 r_j = N_road / (N_road + N_non-road)", "m"),
    ("야간·우천에서 Cityscapes 모델은 도로를 거의 못 찾음 → Mapillary 모델 사용", "c")], size=12.5)

# ================================================================== 6. 벡터·Lanelet2 (B)
s = S[5]
frame(s, "Ⅰ. HD Map 구축 ─ S5 주행 가능 영역, S6 Lanelet2 경계 보정", "HD Map 구축",
      ["S5: LiDAR 연결성 13,453 m² → RGB 확인·2 m 폭 필터 6,619 m² → 주차 차로 복원 7,369 m² (v4)",
       "S6: 연석 단차에만 경계를 맞추고 차로 폭 2.8–4.5 m 제약 → 60개 경계 중 3개 이동(중앙 0.41 m), 라우팅 불변"],
      ["주행 가능 영역 정의", "제약 경계 보정"])
image(s, FIG + "/fig6_drivable.png", BL[0], BL[1], 2.55, 2.4)
text(s, BL[0] + 2.6, BL[1], BL[2] - 2.6, 4.0, [
    ("D₀ = {지면 ∧ 경사 < 0.35 ∧ 궤적과 연결}", "m"),
    ("D₁ = D₀ ∩ {r ≥ 0.45, n ≥ 3}", "m"),
    ("D = D₁ ∘ B = (D₁ ⊖ B) ⊕ B", "m"), ("B: 지름 2 m 원판", "c"),
    ("명제: 열림은 B 를 품지 못하는 부분(폭 < 2 m)을 지운다", "b"),
    ("x ∈ D₁∘B ⇔ ∃ z: x ∈ B_z ⊆ D₁. 폭 < 2 m 통로의 점은 어떤 원판 B_z 에도 다 들어가지 못함 □", "c")], size=12.5)
image(s, FIG + "/fig7_boundaries_lanelet.png", BR[0], BR[1], BR[2], 1.9)
text(s, BR[0], BR[1] + 1.95, BR[2], 2.1, [
    ("노드 i 이동량  δᵢ = median{ 법선 방향 연석까지 거리 }", "m"),
    ("채택 조건: |δᵢ| ≤ 2.5 m,  지지율 ≥ 0.5,  w_lane ∈ [2.8, 4.5] m", "m"),
    ("끝점(공유 노드) 고정, 양 끝으로 갈수록 δ → 0 (연결 보존)", "m"),
    ("제약 없을 때 12개 차로 폭이 1.1–2.2 m 로 줄어드는 과보정 → 제약 후 폭 2.93–4.44 m", "c")], size=12.5)

# ================================================================== 7. S7 활용 (A)
s = S[6]; c13, c14 = CA["logs/drive13.csv"], CA["logs/drive14.csv"]
frame(s, "Ⅰ. HD Map 구축 ─ S7 HiP-AD 지도 변환과 CARLA·Autoware 주행 검증", "HD Map 구축",
      ["Bench2Drive 형식 지도(b2d_map_infos.pkl): 중심선 60, 실선 122, 점선 2, 연석 216, 노면표시 33",
       f"보정 Lanelet2 → CARLA 국민대 월드 + Autoware 정·역방향 자율주행 모두 도착 ({c13['length_m']:.0f} m / {c14['length_m']:.0f} m, 차로 중심 편차 평균 {c13['lane_dev_mean']:.2f} m)"],
      ["HiP-AD 입력 지도와 CARLA 주행 영상"])
image(s, FIG + "/fig8_hipad_map.png", A[0], A[1], 4.6, 3.6)
video(s, "v7_carla_drive", A[0] + 4.8, A[1], A[2] - 4.8, 3.6)
table(s, [["경로", "결과", "거리", "평균 속도", "차로 편차 평균 / p95 / 최대", "계획 궤적 편차 p95"],
          ["정방향 r5_fwd → r7a_bwd", "도착", f"{c13['length_m']:.0f} m", f"{c13['speed_mean']:.2f} m/s", f"{c13['lane_dev_mean']:.2f} / {c13['lane_dev_p95']:.2f} / {c13['lane_dev_max']:.2f} m", f"{c13['traj_dev_p95']:.2f} m"],
          ["역방향 r7a_fwd → r5_bwd", "도착", f"{c14['length_m']:.0f} m", f"{c14['speed_mean']:.2f} m/s", f"{c14['lane_dev_mean']:.2f} / {c14['lane_dev_p95']:.2f} / {c14['lane_dev_max']:.2f} m", f"{c14['traj_dev_p95']:.2f} m"]],
      A[0] + 0.3, A[1] + 3.75, A[2] - 0.6, colw=[2.2, 0.8, 0.9, 1.1, 2.4, 1.5], size=12.5)

# ================================================================== 8. 높이 기준·노면 높이·층 분리 (B)
s = S[7]
frame(s, "Ⅱ. 3D 높이와 경사도 ─ 높이 기준, 노면 높이 추정, 지하 층 분리", "높이·경사도",
      ["높이 기준: z = h_ellipsoid − 136.502 m (광장 원점 노면 = 0). 교내 도로·지하주차장·CARLA 3D 월드 모두 같은 기준",
       f"지하주차장 층 바닥: B1 {GR['B1_floor']['floor_z']:.2f} m · B2 {GR['B2_floor']['floor_z']:.2f} m · B3 {GR['B3_floor']['floor_z']:.2f} m (층고 3.70 / 4.05 m)"],
      ["궤적 아래 노면 높이 (강건 추정)", "GLIM 층 합침 보정: INS 수직속도 적분"])
text(s, *BL, [
    ("정의", "h"),
    ("z_g(p) = median{ z_q : ‖q_xy − p_xy‖ ≤ 2 m,  z_p − 3 ≤ z_q ≤ z_p − 0.5 }", "m"),
    ("p: 주행 궤적 점(라이다 높이),  q: 지면 후보 LiDAR 점", "c"),
    ("성질 1 (L1 최적)", "b"), ("median = argmin_m Σ_q | z_q − m |", "m"),
    ("성질 2 (붕괴점 50 %)", "b"),
    ("이상점(차량 바닥·연석·잡음)이 표본의 절반 미만이면 추정값은 정상 점들의 [min, max] 범위를 벗어나지 않음 → 평균(붕괴점 0)보다 강건", "c"),
    ("Lanelet2 노드 고도", "b"), ("ele(x, y) = z_g( argmin_p ‖p_xy − (x, y)‖ )   (최근접 궤적점)", "m"),
    ("주행하지 않은 r4 고리: 2 m 만에 10 m 낙차(근거 없음) → 양 끝 실측 높이 사이 호 길이 비례 직선", "c")], size=13)
text(s, *BR, [
    ("문제", "h"), ("GLIM 전역 최적화가 모양이 같은 B1·B2 층을 같은 높이로 합침 (수직 관측 부족)", "c"),
    ("보정: 경사로 구간 [t_a, t_b] 에서만 INS 높이 변화를 이식", "b"),
    ("z_INS(t) = − ∫_{t₀}^{t} v_d(τ) dτ     (NED 하향 속도 v_d)", "m"),
    ("Δ(t) = Δ(t_a) + [z_INS(t) − z_INS(t_a)] − [z_GLIM(t) − z_GLIM(t_a)]", "m"),
    ("z(t) = z_GLIM(t) + Δ(t),   층 위에서는 Δ 일정(오프셋 유지)", "m"),
    ("오차 한계", "b"),
    ("|δz| ≤ ∫_{t_a}^{t_b} |δv_d| dτ ≤ b_v (t_b − t_a)  → 적분은 경사로 수십 초에만 쓰므로 표류가 누적되지 않음", "m"),
    ("검증: v_d ≈ −v_wheel · sin θ_pitch 와 일치 확인 · 마지막 잔차는 층 구간에 선형 분배", "c")], size=13)

# ================================================================== 9. 경사로 직선화·CARLA 높이 (B)
s = S[8]
frame(s, "Ⅱ. 3D 높이와 경사도 ─ 층간 경사로 재구성과 CARLA 3D 월드 높이", "높이·경사도",
      ["bag 경사로 lanelet 7–14 m → 위층 접합 시 30–55 % 급경사 → 25 m 이상 묶어 일정 경사(11–15 %)로 재구성",
       "CARLA: 도로 높이 = 중심선 z 의 5 m 3차 Hermite, 도로 밖 = 점군 DEM, 주차장 = lanelet 별 도로"],
      ["명제: 일정 경사가 최대 경사를 최소화", "OpenDRIVE 높이 곡선과 지면 DEM"])
text(s, *BL, [
    ("명제", "h"),
    ("z(0) = z₀, z(L) = z₁ 인 립시츠 높이 곡선 중  max_s |z′(s)|  의 최솟값은 |z₁ − z₀| / L 이고, 직선일 때만 달성된다.", "b"),
    ("증명", "h"),
    ("|z₁ − z₀| = | ∫₀ᴸ z′(s) ds | ≤ ∫₀ᴸ |z′(s)| ds ≤ L · max_s |z′(s)|", "m"),
    ("등호 ⇔ |z′| 가 상수이고 부호가 일정 ⇔ z 는 직선 □", "m"),
    ("적용", "h"),
    ("층고 Δz ≈ 3.7 m:  L = 7 m → ≥ 53 %,   L = 25 m → 14.8 %", "m"),
    ("→ 진입·진출 lanelet 과 이어지는 층 lanelet 을 L ≥ 25 m 로 묶어 직선 경사 (linear_ramps.py) — 시뮬레이터 급정지·충돌체 끼임 제거", "c")], size=13.5)
text(s, *BR, [
    ("도로 높이 (5 m 구간 k, u ∈ [0, 1])", "h"),
    ("z(u) = h₀₀ z_k + h₁₀ Δs m_k + h₀₁ z_{k+1} + h₁₁ Δs m_{k+1}", "m"),
    ("h₀₀ = 2u³ − 3u² + 1,  h₁₀ = u³ − 2u² + u,  h₀₁ = −2u³ + 3u²,  h₁₁ = u³ − u²", "m"),
    ("z(1)=z_{k+1}, z′(1)=m_{k+1} 이 다음 구간 시작과 같음 → C¹ 연속 (경사 불연속 없음) □", "c"),
    ("지면 DEM (1 m 칸)", "h"),
    ("칸 최저점 → 3×3 중앙값 → 21 m 열림(건물·수목 제거) → 가우시안 σ = 3 m", "m"),
    ("z_ground = (1 − w) (z_lane − 0.15) + w · z_DEM,   w = clip((d − 3) / 5, 0, 1)", "m"),
    ("d: 가장 가까운 차선까지 거리. 중심선만으로 만든 높이장은 차선 사이를 삼각형으로 이어 없는 경사(최대 130 %)를 만들었음", "c")], size=13)

# ================================================================== 10. 경사도 결과 (A)
s = S[9]
gt3 = lambda k: (GR[k]["hist"]["3-6"] + GR[k]["hist"]["6-10"] + GR[k]["hist"][">10"]) * 100
frame(s, "Ⅱ. 3D 높이와 경사도 ─ 경사 정의, 오차 전파, 측정 결과", "높이·경사도",
      [f"교내 도로 경사 중앙값 {GR['campus']['median']:.1f} %, 길이의 {gt3('campus'):.0f} % 가 3 % 초과, {GR['campus']['hist']['>10'] * 100:.0f} % 가 10 % 초과 (p90 {GR['campus']['p90']:.1f} %)",
       "지하 통로는 거의 평탄(B1 0.7 %, B3 0.0 %), 층간 경사로 11–15 % · 문제 1 실험 지점: 평지 ±0.3 %, 오르막 +3.9 %, 내리막 −3.8 %"],
      ["lanelet 중심선 경사 (10 m 창)"])
image(s, FIG + "/fig14_grade.png", A[0], A[1], A[2], 2.35)
rows = [["구간", "lanelet", "표본", "중앙값", "p90", "3 % 초과", "바닥 z"]]
for k, nm in [("campus", "교내 도로"), ("B1_floor", "B1 통로"), ("B2_floor", "B2 통로"), ("B3_floor", "B3 통로"), ("B2_ramp", "B1↔B2 경사로"), ("B3_ramp", "B2↔B3 경사로")]:
    r = GR[k]; rows.append([nm, r["n_ll"], f"{r['samples']:,}", f"{r['median']:.1f} %", f"{r['p90']:.1f} %", f"{gt3(k):.0f} %", f"{r['floor_z']:.2f} m" if "floor_z" in r else "–"])
table(s, rows, A[0], A[1] + 2.45, 6.9, colw=[1.7, 0.9, 0.9, 0.9, 0.9, 1.0, 1.0], size=10.5, rowh=0.3)
text(s, A[0] + 7.1, A[1] + 2.45, A[2] - 7.1, 2.3, [
    ("g(s) = | z(s + L) − z(s) | / L,   L = 10 m", "m"),
    ("오차 전파: σ_g = √2 · σ_z / L", "m"),
    ("σ_z = 0.05 m → σ_g ≈ 0.7 %p  (L = 2 m 면 3.5 %p)", "m"),
    ("L 을 키우면 잡음↓ 대신 짧은 급경사를 평균으로 뭉갬 → 차 길이 2배인 10 m 선택", "c"),
    ("실험 지점: 50 m 직선 연쇄, (z_end − z_start)/50, |g|<1 % 평지, >2.5 % 경사", "c")], size=11, fill=PALE)

# ================================================================== 11. 시나리오 (A)
s = S[10]
frame(s, "Ⅲ. 잔차 강화학습 ─ 캠퍼스 돌발 시나리오 8종과 판정", "강화학습",
      ["캠퍼스 돌발 상황 8종을 CARLA(scenarios.py)와 경량 2D 환경(scenario_env.py, dt 0.1 s)에 같은 판정으로 정의",
       "시나리오 지점 70 m, 순항 30–55 km/h 무작위, 발동 시 이미 정지거리 안이면 회피 불가로 분모 제외"],
      ["시나리오 구성과 성공 판정"])
table(s, [["시나리오", "구성", "성공 판정"],
          ["가림 보행자", "갓길 주차 차량(4.7 m) 바로 뒤 보행자 1.6–2.8 m/s, TTC 1.5–3.0 s 에 발동", "충돌 없음 ∧ (TTC ≥ 1 s ∨ 정지 간격 ≥ 1 m)"],
          ["가림 자전거", "주차 차량 뒤 자전거 75° 방향 4–5 m/s", "〃"],
          ["킥보드 끼어들기", "갓길 킥보드 30° 방향 5–7 m/s 로 끼어든 뒤 차로 추종", "〃"],
          ["보행자 튀어나옴", "가림 없이 보행자 1.8–2.8 m/s", "〃"],
          ["오토바이 횡단", "오토바이 4.5–6 m/s 로 차로 횡단", "〃"],
          ["공사 구간", "오른쪽 차로 절반 콘 6개 + 대향차 3대(간격 40–160 m, 7–11 m/s, 양보·갓길 비킴)", "충돌 없음, 콘 이격 ≥ 0.5 m, 60 s 안 통과"],
          ["차로 폐쇄", "오른쪽 차로 전부 폐쇄(콘 13 + 바리케이드) + 작업자 + 대향차 3대", "위 + 작업자 이격 ≥ 1.5 m"],
          ["주차 차량 통과", "주차 차량만 있음 (‘주차 차량 = 무조건 감속’ 지름길 차단)", "기준 주행시간 × 1.5 안"]],
      A[0], A[1] + 0.05, A[2], colw=[1.4, 5.6, 3.6], size=11, rowh=0.36)
text(s, A[0], A[1] + 3.45, A[2], 1.2, [
    ("TTC_t = g_t / (v_ego − v_obj·cos ψ_obj)  (접근 중일 때만),   g_t: 두 OBB 사이 최소 거리", "m"),
    ("기본 제어기(HiP-AD + PID 대역): 감지 지연 0.3 s, 감지 거리 보행자·자전거 35 m · 차량 45 m · 콘 10 m, 가림 물체 뒤 안 보임, 공사 구간 회피 안 함", "c")], size=11.5, fill=PALE)

# ================================================================== 12. 잔차 MDP + PPO (B)
s = S[11]
frame(s, "Ⅲ. 잔차 강화학습 ─ 문제 정의와 PPO", "강화학습",
      ["PID 기본 제어기 위에 정책이 (목표 차로 오프셋, 조향 보정, 가감속 보정)을 더하는 잔차 구조: a = 0 이면 기본 제어기 그대로",
       "SAC·PPO·α-RPO 비교 (시드 5): 성공률 동일(53.4 %, p = 0.99), 충돌률 PPO 2.3 % vs SAC 5.8 % (p = 0.01) → PPO 채택"],
      ["잔차 MDP", "PPO 목적함수와 설정"])
text(s, *BL, [
    ("차량 (운동학 자전거, 축거 2.84 m, dt = 0.1 s)", "h"),
    ("ẋ = v cos ψ,  ẏ = v sin ψ,  ψ̇ = v tan δ / L_wb,  v̇ = a", "m"),
    ("행동 a ∈ [−1, 1]³ → 제어", "h"),
    ("y_ref ← y_ref + clip(3.5·max(a₀, 0) − y_ref, ±0.15)", "m"),
    ("u = u_base(s; y_ref) + diag(0.25 rad, 4 m/s²)·(a₁, a₂)", "m"),
    ("관측 68 (+4 occl, +5 post)", "h"),
    ("ego 8 (속도·횡위치·방위·기본 제어·오프셋·이전 행동) + 가까운 물체 6 × 10 (상대 위치·속도·크기·종류·가림 여부)", "c"),
    ("보상 (v6)", "h"),
    ("r = 0.1 Δx − 0.02 − 0.5(1.5 − TTC)²·dt·1[TTC<1.5] − 0.05‖a‖² − 0.02·1[대향 차로] − 100·1[충돌] − 50·1[이탈] + 20·1[성공] − 30·1[시간 초과]", "m")], size=12.5)
text(s, *BR, [
    ("클리핑 대리 목적", "h"),
    ("L(θ) = E_t[ min( ρ_t Â_t,  clip(ρ_t, 1 − ε, 1 + ε) Â_t ) ],   ρ_t = π_θ(a_t|s_t) / π_old(a_t|s_t)", "m"),
    ("GAE", "h"),
    ("δ_t = r_t + γ V(s_{t+1}) − V(s_t),    Â_t = Σ_{l≥0} (γλ)^l δ_{t+l}", "m"),
    ("잔차 구조의 성질", "h"),
    ("π(a|s) 평균이 0 에서 시작 → 초기 정책 ≈ 기본 제어기: J(π₀) ≈ J(u_base). 정책은 기본 제어기를 고치는 방향만 배움 (탐색 중 대형 사고 감소)", "c"),
    ("설정", "h"),
    ("SB3 2.3.2 · MLP π/V [256, 256] · 병렬 환경 8 · n_steps 1024 · batch 256 · epoch 10 · γ 0.99 · λ_GAE 0.95 · ε 0.2 · lr 3e-4 · 1.5 M step · 평가: 시나리오당 50 에피소드 × 8 × 시드 3–5, Welch t-검정", "c")], size=13)

# ================================================================== 13. Lagrangian + RSS (B)
s = S[12]
frame(s, "Ⅲ. 잔차 강화학습 ─ 위험 제약: PPO-Lagrangian 과 RSS 대향차 cost", "강화학습",
      ["lag: 위험 cost 를 예산 안에 묶는 제약 최적화 → 가림 보행자 29 → 85 %, 튀어나옴 34 → 89 % 로 크게 개선",
       "그러나 공사·차로 폐쇄 0 % (대향차와의 교행 자체가 cost 를 만들어, 예산을 지키는 유일한 방법이 ‘서 있기’가 됨)"],
      ["제약 MDP 와 쌍대 상승", "RSS 반대 방향 안전거리 유도"])
text(s, *BL, [
    ("문제", "h"), ("max_π J_R(π)   s.t.   J_C(π) = E[Σ_t c_t] ≤ d,    d = 2", "m"),
    ("c_t = 1[TTC_t < 1.5 s] + 5·1[충돌_t]", "m"),
    ("라그랑주 쌍대", "h"), ("L(π, λ) = J_R(π) − λ (J_C(π) − d),   min_{λ≥0} max_π L", "m"),
    ("∂L/∂λ = −(J_C − d)  →  사영 경사 하강", "m"),
    ("λ ← clip( λ + η (Ĵ_C − d), 0, λ_max ),   η = 0.05, λ_max = 5", "m"),
    ("정책 단계는 보상 r_t − λ c_t 로 PPO 한 번 = max_π L(π, λ)", "c"),
    ("해석: Ĵ_C > d 이면 λ 증가 → 위험 행동의 대가 증가. 실현 가능한 π 가 없으면 λ 는 λ_max 에 붙고 정책은 cost 0 인 ‘정지’로 수렴", "c")], size=13)
text(s, *BR, [
    ("가정", "h"), ("반응 시간 ρ 동안 등속, 이후 각자 최대 감속 a_b 로 정지 (서로 마주 봄)", "c"),
    ("각 차의 정지까지 이동 거리", "h"), ("sᵢ = vᵢ ρ + vᵢ² / (2 a_b),   i ∈ {ego, 대향}", "m"),
    ("명제", "h"),
    ("종방향 틈 g ≥ d_min = s_ego + s_opp 이면 두 차가 모두 정지할 때까지 만나지 않는다", "b"),
    ("증명: 두 차는 서로를 향해 움직이므로 정지까지 가까워지는 총 거리는 s_ego + s_opp. g 가 이보다 크면 정지 후에도 틈 > 0 □", "c"),
    ("구현 (ρ = 0.5 s, a_b = 4 m/s²)", "h"),
    ("위반 ⇔ g < 0.5v_e + v_e²/8 + 0.5v_o + v_o²/8   ∧   횡 틈 < 0.3 m", "m"),
    ("횡 조건이 없으면 멈춰서 비켜 준 대향차 옆을 지나는 정상 교행까지 위반으로 셈", "c")], size=13)

# ================================================================== 14. rlag (B)
s = S[13]; rl = SC["rl"]
mu = lambda v, k="sr": sum(rl[v][k]) / len(rl[v][k]) * 100
frame(s, "Ⅲ. 잔차 강화학습 ─ 제안: 기준 운전 정규화 예산 (rlag) 과 절제 실험", "강화학습",
      [f"rlag = lag + RSS 대향차 cost + 공사·폐쇄 cost × 0.1 → occl 결합 {mu('ppo+occl+rlag'):.1f} % (PPO {mu('ppo'):.1f} %, p = {rl['ppo+occl+rlag']['p']:.3f})",
       f"충돌률 {mu('ppo', 'coll'):.1f} → {mu('ppo+occl+rlag', 'coll'):.1f} % · 시나리오별 λ_k(klag)는 λ 가 0 ↔ 5 진동 ({mu('ppo+klag'):.1f} %)"],
      ["명제: 정규화 예산의 실현 가능성", "변형별 성공률 (평균 ± 표준편차, 점: 충돌률)"])
text(s, *BL, [
    ("관찰", "h"),
    ("폐쇄를 100 % 통과하는 손으로 짠 기준 운전 π_ref 도 cost ≈ 36 (TTC) / 23 (RSS) ≫ d = 2 → 원래 제약은 실현 불가", "c"),
    ("정규화", "h"), ("c′_t = α_k c_t,   α_k = d / C_k^ref   (C_k^ref > d 인 시나리오 k)", "m"),
    ("명제", "h"),
    ("시나리오 분포 p_k 에서  J′_C(π_ref) = Σ_k p_k α_k C_k^ref ≤ d  → π_ref 는 정규화 제약을 만족, 실현 가능 집합이 비지 않는다", "b"),
    ("증명: α_k C_k^ref = d (정규화 시나리오), 나머지는 C_k^ref ≤ d → 가중 평균 ≤ d □", "c"),
    ("의미: 실현 가능한 정책이 있으므로 쌍대 변수 λ 가 λ_max 로 발산하지 않고, ‘정지’ 이외의 해가 남는다. 단일 λ 를 공유해 klag 의 진동도 피함", "c")], size=13)
image(s, FIG + "/fig10_rl_ablation.png", *BR)

# ================================================================== 15. 진단 → post (B)
s = S[14]; pp = rl.get("ppo+occl+post+rlag")
frame(s, "Ⅲ. 잔차 강화학습 ─ 실패 원인 진단과 진입 이후 보강 (post)", "강화학습",
      ["다봉성 진단: 강제 진입은 충돌만 증가(최대 35 %), 강제 대기는 이득 없음 → Diffusion 정책은 직접 해법 아님",
       "실패 분해: 공사·폐쇄 실패의 80–96 % = 60 s 시간 초과, 대향차와 ego 가 모두 서는 교착 (틈은 존재)"],
      ["통과 폭 관측 (Minkowski 팽창)", "교착 벌점의 효과 (기대 수익 비교)"])
text(s, *BL, [
    ("정의 (앞 25 m, 대향차는 3 s 뒤 위치까지 포함)", "h"),
    ("F = [y_min, y_max] \\ ⋃ᵢ [ yᵢ − wᵢ/2 − m,  yᵢ + wᵢ/2 + m ],   m = W_ego/2 + 0.3", "m"),
    ("관측: F 의 가장 넓은 구간 [y_lo, y_hi] 의 경계·폭, 대향차 양보 정지 여부, 콘 끝까지 거리", "c"),
    ("보조정리", "h"), ("ego 중심 y ∈ F  ⇒  모든 물체 i 와 횡 틈 ≥ 0.3 m", "b"),
    ("증명: y ∉ [yᵢ − wᵢ/2 − m, yᵢ + wᵢ/2 + m] ⇒ |y − yᵢ| > wᵢ/2 + W/2 + 0.3 ⇒ 두 상자의 횡 간격 > 0.3 m □", "c"),
    ("교착 상태의 실제 F", "h"), ("공사 [1.33, 3.52] m,   폐쇄 [2.88, 3.52] m   (ego 는 3.9 m 에 서 있었음)", "m")], size=13)
rows_post = None
if pp:
    rows_post = [["시드", "s0", "s1", "s2", "s3", "s4"], ["8종 평균 성공 %"] + [f"{x * 100:.1f}" for x in pp["sr"]], ["충돌 %"] + [f"{x * 100:.1f}" for x in pp["coll"]]]
text(s, BR[0], BR[1], BR[2], 2.75, [
    ("벌점: 공사·폐쇄에서 v < 0.5 m/s 이고 F ≠ ∅ 이면 −0.1 / step", "m"),
    ("통과 시도 수익 ≈ (1 − p)·R_s − 100 p,  R_s ≈ 20 + 0.1·45 = 24.5 (p: 충돌 확률)", "m"),
    ("끝까지 대기 수익:  전 −0.02·600 − 30 = −42  →  후 −0.12·600 − 30 = −102", "m"),
    ("통과가 유리한 조건:  전 p < 0.53  →  후 p < 1.0 (항상)", "m"),
    ("즉 벌점은 ‘대기’를 지배 전략에서 끌어내린다. 단, 통과 시 충돌 회피는 정책이 따로 배워야 함", "c")], size=13)
if rows_post: table(s, rows_post, BR[0] + 0.1, BR[1] + 2.85, BR[2] - 0.2, colw=[1.8, 1, 1, 1, 1, 1], size=10.5, rowh=0.36)

# ================================================================== 16. 시나리오별 결과 (A)
s = S[15]
KN = [("ped_occluded", "가림 보행자"), ("bike_occluded", "가림 자전거"), ("scooter_cutin", "킥보드 끼어들기"), ("ped_dart", "보행자 튀어나옴"),
      ("moto_cross", "오토바이 횡단"), ("construction", "공사 구간"), ("construction_closure", "차로 폐쇄"), ("parked_clear", "주차 차량 통과")]
VS = [v for v in ["base", "sac", "ppo", "ppo+lag", "ppo+occl", "ppo+rlag", "ppo+occl+rlag", "ppo+occl+post+rlag"] if v in rl]
lab = {"base": "PID", "sac": "SAC", "ppo": "PPO", "ppo+lag": "+lag", "ppo+occl": "+occl", "ppo+rlag": "+rlag", "ppo+occl+rlag": "+occl+rlag", "ppo+occl+post+rlag": "+post"}
rows = [["시나리오 (성공률 %)"] + [f"{lab[v]} ({rl[v]['n']})" for v in VS]]
for k, kn in KN: rows.append([kn] + [f"{rl[v]['kind'][k] * 100:.0f}" for v in VS])
rows.append(["평균 성공률"] + [f"{mu(v):.1f}" for v in VS]); rows.append(["충돌률"] + [f"{mu(v, 'coll'):.1f}" for v in VS])
frame(s, "Ⅲ. 잔차 강화학습 ─ 시나리오별 성과 (경량 환경, 시드 평균)", "강화학습",
      [f"제안 occl+rlag: 평균 {mu('ppo+occl+rlag'):.1f} %, 가림 보행자 29 → 79 %, 튀어나옴 34 → 85 %, 오토바이 75 → 93 % · 남은 약점은 공사·폐쇄",
       f"+post: 시드 3/5 가 교착을 풀어 공사 42–48 %, 평균 71–76 % (최고) · 2/5 는 교착 잔존 → 평균 {mu('ppo+occl+post+rlag'):.1f} ± 9.6 %, 시드 안정화가 과제" if pp else ""],
      ["변형 × 시나리오 성공률 (괄호: 시드 수)"])
table(s, rows, A[0], A[1] + 0.05, A[2], colw=[1.9] + [1.0] * len(VS), size=11, rowh=0.38, hl_col=VS.index("ppo+occl+rlag") + 1)
text(s, A[0], A[1] + 4.3, A[2], 0.45, [("평가: 시나리오당 고정 시드 50 에피소드, 결정적 정책. 음영 열 = 제안(occl+rlag). lag 계열은 돌발 대응을 크게 올리지만 공사·폐쇄를 포기하는 경향", "c")], size=12.5)

# ================================================================== 17. CARLA 폐루프 (A)
s = S[16]; CR = SC.get("carla", {}); CX = {}
for f_ in glob.glob(os.path.join(R, "../logs/carla_rl/*.csv")):          # 시간 초과율 · CARLA 충돌 센서(연석·지형 포함) 접촉률
    for r_ in csv.DictReader(open(f_)):
        fam = re.sub(r"_s\d+$", "", r_["policy"]); CX.setdefault(fam, []).append((r_["success"] == "0" and r_["collided"] == "0", r_["carla_col"] == "1"))
CX = {k: (sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)) for k, v in CX.items()}
frame(s, "Ⅳ. CARLA 검증 ─ 잔차 정책의 국민대 3D 월드 폐루프 이식", "CARLA 검증",
      ["ego = CARLA 물리 차량(링컨 MKZ), 캠퍼스 경로 3곳(150 m, 경사 −1.7 / +3.8 / +3.2 %) × 8종 × 5회",
       "관측 = 경로 Frenet 좌표로 학습 형식 그대로 · 물체 거동은 학습 환경을 CARLA 액터로 투영 · 인지는 참값"],
      ["sim2sim 이식 방법과 결과"])
text(s, A[0], A[1], 4.6, 4.7, [
    ("Frenet 변환", "h"),
    ("s = 경로 호 길이 투영,  d = (p − c(s))·n_left,  ψ = −(yaw − θ(s))", "m"),
    ("CARLA 는 왼손 좌표 (y 오른쪽) → n_left = (sin θ, −cos θ), 조향 부호 반전", "c"),
    ("조향 (곡률 피드포워드 + 측정 이득 역보정)", "h"),
    ("tan δ = tan δ_F + L·κ(s),   steer = −δ / (δ_max · g(v)),   g(v) ≈ 0.93 − 0.01 v", "m"),
    ("2D 도로는 직선 → Frenet 조향만 넣으면 곡선에서 바깥으로 밀림. g(v): 실측 δ_eff/δ_cmd 0.73–0.91", "c"),
    ("종방향 (속도 추종 이상화)", "h"),
    ("v ← v + a·dt  를 진행 방향 속도로 직접 지정", "m"),
    ("실측: brake 0.1 에서 이미 9–13 m/s² 포화, 저단 엔진 브레이크 −5 m/s² → 페달 대응표로는 작은 감속이 급정지 (첫 평가의 60 s 정지 원인)", "c")], size=12.5)
if CR:
    fams = [f for f in ["base", "ppo", "ppo+occl+rlag", "ppo+occl+post+rlag"] if f in CR]
    rows = [["시나리오 (성공률 %)"] + [f"{lab[f]} ({CR[f]['seeds']})" for f in fams]]
    for k, kn in KN: rows.append([kn] + [f"{CR[f]['kind'].get(k, float('nan')) * 100:.0f}" for f in fams])
    rows.append(["평균 성공률"] + [f"{CR[f]['sr'] * 100:.1f}" for f in fams]); rows.append(["충돌률"] + [f"{CR[f]['coll'] * 100:.1f}" for f in fams])
    rows.append(["시간 초과 / 연석 접촉"] + [f"{CX[f][0] * 100:.0f} / {CX[f][1] * 100:.0f}" for f in fams])
    table(s, rows, A[0] + 4.8, A[1], A[2] - 4.8, colw=[1.9] + [1.2] * len(fams), size=11, rowh=0.335, hl_col=(fams.index("ppo+occl+rlag") + 1) if "ppo+occl+rlag" in fams else None)
    text(s, A[0] + 4.8, A[1] + 4.48, A[2] - 4.8, 0.3, [("정책 시드당 120 에피소드 · post 는 경량 환경 상위 3 시드(s1, s2, s4)", "c")], size=12.5)

# ================================================================== 18. 결론 (B)
s = S[17]; _T = CT["test"]; _W = CT["wam"]
frame(s, "Ⅶ. 결론 ─ 기여와 남은 과제", "결론",
      ["bag 1개 + 정사영상 → 정합·라벨·벡터·Lanelet2·B2D 지도·CARLA 3D 월드(지하 3층, v2 장식)까지 수작업 라벨 없이 자동 구축",
       f"돌발 8종 CARLA 폐루프(인지 오차 포함): 성공 49 → 96 %, 충돌 0 % · 물체 밀집(dense): PID {_T['pid']['carla_dense']['sr'] * 100:.0f} → {_T['dense_ft2_s0']['carla_dense']['sr'] * 100:.0f} %"],
      ["기여", "한계와 다음 단계"])
text(s, *BL, [
    ("① 자동 HD Map 파이프라인", "h"), ("정합 RMSE 0.14 m, 제약 경계 보정(차로 폭 2.93–4.44 m), 라우팅 보존", "c"),
    ("② 3D 높이·경사 모델", "h"), ("강건 노면 높이 + INS 층 분리 + 최소-최대 경사 경사로 + C¹ 도로 높이 → 교내 경사 중앙값 2.2 %, 층간 11–15 %", "c"),
    ("③ 실현 가능한 위험 제약", "h"), ("RSS 대향차 cost + 기준 운전 정규화 예산: 제약이 실현 가능함을 보이고(명제), 단일 λ 로 안정 학습", "c"),
    ("④ 실패 분해 → 하이브리드 → dense 이어 학습", "h"), (f"CARLA 성공 49 → 96 %, 충돌 0 % · 물체 밀집 CARLA {_T['final_s0']['carla_dense']['sr'] * 100:.0f} → {_T['dense_ft2_s0']['carla_dense']['sr'] * 100:.0f} % (기본 {_T['dense_ft2_s0']['carla']['sr'] * 100:.0f} % 유지)", "c"),
    ("⑤ WAM 하위 제어 진단", "h"), (f"추종 벤치마크에서 우세한 계층 제어·잔차가 B2D 폐루프에서는 DS {_W['b2d_pid_ctrl6']['ds']:.1f} → {_W['cascade_ctrl6']['ds']:.1f} / {_W['cascade_res_ctrl6']['ds']:.1f}: 정지 요구 응답이 안전을 좌우함을 확인 → 안전 병합(조향 cascade, 강제 제동·출발 보조는 B2D 규칙) DS {_W['cascade_safel_ctrl6']['ds']:.1f}, B2D PID 보다 높음", "c")], size=12.5)
text(s, *BR, [
    ("한계", "h"),
    ("• 인지는 HiP-AD 형 통계 오차 모델. 실제 검출 폐루프는 B2D 서버 평가와 연계", "c"),
    ("• dense 이어 학습은 시드 편차가 큼 (2D dense 40–82 %), 지금은 s0 하나만 CARLA 검증", "c"),
    ("• WAM 폐루프는 6 경로 1회 → 경로 수·반복이 적어 경향만 확인", "c"),
    ("다음 단계", "h"),
    ("• WAM 하위 제어: 최선안(병합 + 출발 보조) 을 B2D 220 경로로 확인, 24330 추돌(계획 정지 신호 깜빡임)은 계획 쪽 평활도로 대응, 선행차·급정지 포함 잔차 재학습", "c"),
    ("• 최종 v4H 교사·학생(12-09/10 공개 예정)으로 교체, 교사 1 회 순전파 경로 가속", "c"),
    ("• dense 시드 안정화(BC 초기화), LiDAR 콘 검출 구현, 주간 bag 으로 노면표시 GT", "c")], size=12.5)

# ================================================================== Ⅴ. 성능 개선: 물체 밀집(dense) 이어 학습 (A, 12-07 추가)
s = _EXTRA["dense"]; T_ = CT["test"]
frame(s, "Ⅴ. 성능 개선 ─ 물체 밀집(dense) 시나리오와 이어 학습, v2 월드 재검증", "성능 개선",
      [f"dense: 주차 행렬·보행자 무리·인도 행인·대향 버스·작업자·드럼 추가 → 최종 정책 2D dense {T_['final_s0']['dense']['sr'] * 100:.1f} % 로 붕괴 (PID {T_['pid']['dense']['sr'] * 100:.1f} %)",
       f"이어 학습 ft → ft2 (대향차 줄서기·구간 앞 대기): CARLA dense {T_['final_s0']['carla_dense']['sr'] * 100:.1f} → {T_['dense_ft2_s0']['carla_dense']['sr'] * 100:.1f} %, 기본 {T_['dense_ft2_s0']['carla']['sr'] * 100:.1f} % 유지"],
      ["v2 CARLA 월드  ·  시험 세트별 성공률 / 충돌률 (%)"])
image(s, os.path.join(R, "test_report/figs_final_s0/world_v2.jpg"), A[0], A[1], 4.3, 2.55)
text(s, A[0], A[1] + 2.62, 4.3, 2.1, [
    ("v2 월드 (12-02, 이후 모든 CARLA 시험 기준)", "h"),
    ("주간 VWorld 정사영상 색으로 지면·건물(지붕·창) 채색, 나무, 1.5 m 연석 판 · 행위자 49.5 k → 27 k 로 줄여 5.6 → 25 fps", "c"),
    ("연석 판을 4 m 로 두면 곡선에서 차로로 0.4 m 침범 → 2 번 지점 충돌(성공 96 → 87.5 %) → 1.5 m 로 고정", "c"),
    ("시험 보고서: make_report.sh <정책> 한 줄로 2D 8 종 × 50 × (기본·dense) + CARLA 3 지점 × 5 회 → PDF 자동 생성", "c")], size=11)
TAGS = [("pid", "PID 기본 제어기"), ("final_s0", "최종 하이브리드 (dense 전)"), ("dense_ft_s0", "+ dense 이어 학습 ft"), ("dense_ft2_s0", "+ ft2 (제안)")]
f_ = lambda d: f"{d['sr'] * 100:.1f} / {d['coll'] * 100:.1f}" if d else "-"
rows = [["정책 (s0)", "2D 기본", "2D dense", "CARLA 기본", "CARLA dense"]] + [[nm] + [f_(T_.get(t, {}).get(k)) for k in ("base", "dense", "carla", "carla_dense")] for t, nm in TAGS]
table(s, rows, A[0] + 4.5, A[1], A[2] - 4.5, colw=[2.4, 1.1, 1.1, 1.1, 1.1], size=11, rowh=0.4, hl_col=None)
seeds = [f"dense_ft2_s{i}" for i in range(5) if f"dense_ft2_s{i}" in T_]
rows = [["ft2 시드"] + [t[-2:] for t in seeds], ["2D 기본"] + [f"{T_[t]['base']['sr'] * 100:.1f}" for t in seeds], ["2D dense"] + [f"{T_[t]['dense']['sr'] * 100:.1f}" for t in seeds]]
table(s, rows, A[0] + 4.5, A[1] + 2.2, A[2] - 4.5, colw=[2.4] + [1.0] * len(seeds), size=11, rowh=0.36)
text(s, A[0] + 4.5, A[1] + 3.4, A[2] - 4.5, 1.3, [
    ("해석", "h"),
    ("• dense 에서 무너진 원인은 새 물체(인도 행인·대향 버스 등)에 대한 과반응 정지 → 이어 학습으로 회복, 충돌률도 15.8 → 2.8 % (2D dense)", "c"),
    ("• 시드 편차가 큼 (2D dense 40–82 %): s0 만 CARLA 검증. 다른 시드는 대기 교착이 남음 → 시드 안정화가 다음 과제", "c"),
    ("성공 / 충돌 % · 2D 8 종 × 50 회, CARLA 3 지점 × 8 종 × 5 회 (인지 오차·경계 보호 포함)", "c")], size=11)
s.notes_slide.notes_text_frame.text = "물체를 늘린 dense 시나리오에서는 기존 정책이 과반응해 무너졌고, 두 단계 이어 학습으로 CARLA 에서도 80 % 수준으로 회복했습니다."

# ================================================================== Ⅵ. WAM 궤적 추종 제어 (B, 12-07 추가)
s = _EXTRA["trk"]; TK = CT["track"]
frame(s, "Ⅵ. WAM 궤적 추종 ─ B2D PID → 계층 제어(MPC + PP·PID) + 잔차 PPO", "WAM 제어",
      ["졸업 논문 WAM(LaQ-AD) 궤적은 고정, 그 궤적을 따라가는 하위 제어를 개선 (강화학습 목적 = PID 성능 개선)",
       "B2D PID 약점: 조준점 1 개, 이진 제동, 스로틀 변화 제한 → 4 타운 × 3 과제 × 20–80 km/h × 3 = 216 회 비교"],
      ["계층 제어 구조와 잔차", "추종 벤치마크 (216 회 평균, CARLA 동기 20 Hz)"])
text(s, *BL, [
    ("상위 MPC (10 Hz)", "h"),
    ("횡: x = (e_y, e_ψ),  x⁺ = A x + B δ + E κ,  min Σ (xᵀQx + R Δδ²)", "m"),
    ("종: 속도 MPC → 목표 가속도 a*  (|a*| ≤ a_max, jerk 제한)", "m"),
    ("하위 (20 Hz)", "h"),
    ("조향 = 순수 추종 PP + 상위 δ 보정,  가감속 = PID(a*) → 페달 역맵 (sysid_pedal: 속도 × 페달 → 가속도 표)", "c"),
    ("잔차 PPO", "h"),
    ("δ = δ_c + 0.05·a₀,   a = a* + 1.5·a₁,   (a₀, a₁) ∈ [−1, 1]²", "m"), ("행동 0 이면 cascade 그대로", "c"),
    ("보상 = −(cte, 속도 오차, 과속, jerk, 정지 오차) 가중합, SB3 PPO 650 k step (v1) · v2 는 속도·정지 가중을 올려 v1 에서 이어 학습", "c"),
    ("CARLA 실측: 관성 주행만으로 −3 ~ −4.7 m/s², 6 m/s 아래에서 brake ≥ 0.01 이면 바퀴 잠김 −20 m/s²", "c")], size=12)
CN = [("b2d", "B2D PID"), ("pp_pid", "PP + PID"), ("cascade", "cascade"), ("res_v1_650k", "cascade + 잔차")]
g = lambda n, k, f="{:.2f}": f.format(TK[n][k]) if n in TK and TK[n].get(k) is not None else "-"
rows = [["지표"] + [nm for _, nm in CN],
        ["횡오차 RMS (m)"] + [g(n, "cte_rms") for n, _ in CN],
        ["속도 오차 RMS (m/s)"] + [g(n, "v_err_rms") for n, _ in CN],
        ["과속 (m/s)"] + [g(n, "v_over") for n, _ in CN],
        ["jerk RMS (m/s³)"] + [g(n, "jerk_rms", "{:.1f}") for n, _ in CN],
        ["최소 종가속도 (m/s²)"] + [g(n, "a_lon_min", "{:.1f}") for n, _ in CN],
        ["제동 전환 (회/주행)"] + [g(n, "brake_toggles", "{:.1f}") for n, _ in CN],
        ["정지선 오차 (m)"] + [g(n, "stop_err") for n, _ in CN],
        ["완주 / 216"] + [f"{TK[n]['n'] - TK[n]['fail']}" if n in TK else "-" for n, _ in CN]]
table(s, rows, BR[0], BR[1], BR[2], colw=[1.9, 1.0, 1.0, 1.0, 1.15], size=10.5, rowh=0.3, hl_col=4)
v2 = CT.get("res_v2_val", {}); v2b = min((v for k, v in v2.items() if k.startswith("ppo_")), key=lambda v: v["score"], default=None); v1r = v2.get("ref_res_v1_ppo_650000_steps")
text(s, BR[0], BR[1] + 2.8, BR[2], 1.25, [
    ("• 잔차: 같은 경로에서 cascade 대비 횡오차 개선 93 % · jerk 는 B2D 의 1/3, 급제동 −11.5 → −6.1 m/s²", "c"),
    ("• 남은 실패 1 회(Town03 정지 80 km/h)는 모든 제어기 공통", "c"),
    (f"• v2 이어 학습: 검증 점수(낮을수록 좋음) 최고 {v2b['score']:.2f} (200 k) 로 v1 {v1r['score']:.2f} 를 넘지 못함" if v2b and v1r else "", "c")], size=11)
s.notes_slide.notes_text_frame.text = "졸업 논문 WAM 모델의 궤적을 따라가는 하위 제어기를 바꾸는 실험입니다. 추종 지표만 보면 계층 제어와 잔차가 B2D PID 보다 확실히 좋습니다."

# ================================================================== Ⅵ. WAM B2D 폐루프 (A, 12-07 추가)
s = _EXTRA["wam"]; W_ = CT["wam"]; wb, wc, wr = W_["b2d_pid_ctrl6"], W_["cascade_ctrl6"], W_["cascade_res_ctrl6"]
frame(s, "Ⅵ. WAM 궤적 추종 ─ LaQ-AD B2D 폐루프에서 제어기만 교체", "WAM 제어",
      [f"B2D 6 경로 · 학생 GRPO full_s0 + v2 교사(고속 서버 {wb.get('teacher_ms', 0):.0f} ms/호출) · 같은 계획에 제어기만 교체",
       f"DS: B2D PID {wb['ds']:.1f} → cascade {wc['ds']:.1f} → + 잔차 {wr['ds']:.1f} (차량 충돌 {wb['coll_veh']} / {wc['coll_veh']} / {wr['coll_veh']}): 추종 이득이 폐루프 안전으로 안 이어짐"],
      ["경로별 DS 와 급정거 경로의 제동 명령"])
image(s, FIG + "/fig15_wam_ctrl.png", A[0], A[1], A[2], 2.95)
lg = lambda w: ", ".join(f"{k} {v:.1f} s" for k, v in w.get("brake_lag_s", {}).items() if v and v > 0.3)
text(s, A[0], A[1] + 3.0, A[2] / 2 - 0.1, 1.75, [
    ("원인 ① 정지 요구에 대한 응답", "h"),
    (f"WAM 이 급정지 계획을 내면 B2D PID 는 즉시 이진 제동(1.0). cascade 는 감속 상한·MPC 평활로 제동이 늦고 약함: B2D 가 제동하는 틱의 평균 제동 {wc['brake_when_pid_brakes']:.2f}, 제동 개시 지연 중앙값 {lg(wc)}", "c"),
    ("→ Town10HD 같은 지점(24330·24340)에서 선행차 추돌. 반대로 PID 가 추돌한 26406 은 cascade 가 100 점", "c")], size=11)
text(s, A[0] + A[2] / 2 + 0.1, A[1] + 3.0, A[2] / 2 - 0.1, 1.75, [
    ("원인 ② 잔차의 학습 분포", "h"),
    (f"잔차는 장애물 없는 추종 과제로 학습 → 평균 가속 잔차 +0.17–0.38 m/s², T 교차로에서는 B2D 가 제동하는 동안 제동 0 (지연 {wr['brake_lag_s'].get('28111', 0):.1f} s). 제어 계산 {wc['ctrl_ms']:.1f} / {wr['ctrl_ms']:.1f} ms (p99 {wr['ctrl_ms_p99']:.1f} ms)", "c"),
    ("다음: 급정지·저속 계획에서는 B2D 제동 규칙 우선(안전 병합, 다음 장), 선행차·급정지 계획을 넣어 잔차 재학습, 220 경로 서버 평가", "b")], size=11)
s.notes_slide.notes_text_frame.text = "같은 WAM 계획에 제어기만 바꿔 B2D 폐루프를 돌렸습니다. 부드럽게 따라가는 제어기가 급정지 요구에는 늦게 반응해 추돌이 늘었습니다. 하위 제어에서 중요한 것은 추종 정확도보다 정지 요구에 대한 응답이라는 점을 확인했습니다."

# ================================================================== Ⅵ. WAM 안전 병합 (B, 12-07 추가, 6 경로 결과 완료)
s = _EXTRA["safe"]; W_ = CT["wam"]
_ds = lambda n: f"{W_[n]['ds']:.1f}" if n in W_ else "TBD"
frame(s, "Ⅵ. WAM 궤적 추종 ─ 안전 병합: 조향은 cascade, 정지·출발은 B2D 규칙", "WAM 제어",
      ["같은 계획으로 계산만 하던 그림자 B2D PID 의 제동·가속 판단을 cascade 출력에 병합 (조향은 항상 cascade, 추가 계산 없음)",
       f"6 경로 DS: 병합만 {_ds('cascade_safe_ctrl6')} (cascade {_ds('cascade_ctrl6')}) · + 출발 보조 {_ds('cascade_safel_ctrl6')} · + 제동 0.5 s 유지 {_ds('cascade_safelh_ctrl6')}"],
      ["병합 규칙과 진단 과정", "6 경로 결과"])
text(s, *BL, [
    ("병합 규칙 (WAM_SAFE=1)", "h"),
    ("그림자 B2D 제동 & (desired < 0.4 m/s 또는 v / desired > 1.25) → 제동 1.0 · 가속 0", "c"),
    ("그림자 B2D 제동이지만 완만(1.1 < v / desired ≤ 1.25) → 가속만 0, 제동은 cascade", "c"),
    ("진단 1: 병합만 (끝남)", "h"),
    ("24340 은 13.9 → 60 으로 개선. 24330 은 여전히 추돌: WAM 계획의 정지 신호가 한 틱씩 깜빡임(3.95·4.05·4.45·4.65 s) → 병합도 한 틱만 제동, 계획이 계속 정지를 낸 것은 충돌 0.15 s 전(6.0 s)", "c"),
    ("28111 막힘(100 → 32): 강제 제동으로 완전히 선 뒤, 그림자 B2D 는 가속 0.3–0.5 를 내는데 cascade 의 정지 출발 논리가 출발 못 함", "c"),
    ("보완과 결과", "h"),
    (f"① 출발 보조 (WAM_SAFE_LAUNCH): v < 1 m/s 에서 B2D 가속이 크면 그것을 사용 → 28111 32 → 100, 24340 60 → 100, DS {_ds('cascade_safel_ctrl6')} (B2D PID {_ds('b2d_pid_ctrl6')})", "c"),
    (f"② 제동 유지 (WAM_SAFE_HOLD = 0.5 s): 강제 제동 뒤 0.5 s 제동 1.0 유지 → 오히려 DS {_ds('cascade_safelh_ctrl6')}: 26406 에서 교차로 안 정지가 길어져 차량 충돌 2 회(100 → 36), 24340 막힘 → 채택 안 함", "c")], size=11)
RUNS = [("b2d_pid_ctrl6", "B2D PID"), ("cascade_ctrl6", "cascade"), ("cascade_safe_ctrl6", "병합"), ("cascade_safel_ctrl6", "+출발"), ("cascade_safelh_ctrl6", "+유지")]
def _rds(n, rid):
    if n not in W_: return "TBD"
    r = [x for x in W_[n]["routes"] if x["id"] == rid]
    return f"{r[0]['ds']:.0f}" if r else "-"
_v = lambda n, k, f="{:.0f}": f.format(W_[n][k]) if n in W_ else "TBD"
rows = [["지표"] + [nm for _, nm in RUNS],
        ["DS"] + [_v(n, "ds", "{:.1f}") for n, _ in RUNS],
        ["RC (%)"] + [_v(n, "rc", "{:.1f}") for n, _ in RUNS],
        ["차량 충돌"] + [_v(n, "coll_veh") for n, _ in RUNS],
        ["막힘"] + [_v(n, "blocked") for n, _ in RUNS]] + \
       [[f"{rid} {nm}"] + [_rds(n, rid) for n, _ in RUNS] for rid, nm in (("24330", "급정거"), ("24340", "제어 상실"), ("26406", "보행자"), ("26956", "교차로"), ("27515", "-"), ("28111", "T 교차로"))]
_nm = {r["id"]: r.get("name", "") for r in W_["b2d_pid_ctrl6"]["routes"]}
for row in rows[5:]:
    rid = row[0].split()[0]; row[0] = f"{rid} " + _nm.get(rid, "").replace("SignalizedJunctionRightTurn", "SignalJunc").replace("PedestrianCrossing", "PedCross").replace("Route", "")
table(s, rows, BR[0], BR[1], BR[2], colw=[2.0, 0.9, 0.9, 0.9, 1.0, 1.25], size=10, rowh=0.27, hl_col=None)
text(s, BR[0], BR[1] + 3.1, BR[2], 0.95, [
    ("• 열은 누적(병합 → +출발 보조 → +0.5 s 제동 유지), 경로별 칸은 DS. 6 경로 1 회라 경로 하나가 평균을 크게 흔듦 → 최선안은 B2D 220 경로로 확인", "c"),
    ("• 최선 = 병합 + 출발 보조: 조향은 cascade(부드러운 추종), 정지·출발 판단은 B2D 규칙. 남은 24330 추돌은 계획의 정지 신호 깜빡임 → 제어기가 아니라 계획 쪽 평활도 문제", "c")], size=10.5)
s.notes_slide.notes_text_frame.text = "제어기 교체에서 드러난 정지 응답 문제를 막기 위해 B2D 의 제동 규칙을 cascade 에 병합했습니다. 병합만으로는 정지 후 재출발을 못 하는 문제가 남아 출발 보조를 더했고, 이 조합이 6 경로 평균 86.7 점으로 B2D PID 83.5 점보다 높았습니다. 제동 유지는 교차로 안 정지를 길게 만들어 오히려 나빠져 채택하지 않았습니다."

# ================================================================== Ⅵ. 교사·학생 동시 폐루프를 위한 경량화 (12-07 추가, 학습 없음)
s = _EXTRA["light"]
import glob as _g, numpy as _np
_TL = os.path.join(R, "..", "rl", "teacher_lite", "results_ctx")
_RB = {r["cfg"]: r for r in json.load(open(f"{_TL}/reduce_bench.json"))["summary"]} if os.path.exists(f"{_TL}/reduce_bench.json") else {}
def _prof(name):                                            # 학생 단계별 ms 중앙값(교사 호출 틱 제외), 없으면 None
    fs = sorted(_g.glob(os.path.join(R, "..", "rl", "wam_cl", "runs", name, "save", "ctrl_*.npz")))
    if not fs: return None
    L = _np.concatenate([_np.load(f)["log"][1:] for f in fs]); L = L[L[:, 12] < 1500]
    return dict(base=float(_np.median(L[:, 12])), **{k: float(_np.median(L[:, 14 + i])) for i, k in enumerate(("jpeg", "teacher", "pipe", "model", "json", "vis"))}) if L.shape[1] >= 20 else None
P0, P1, P2 = _prof("prof_io0"), _prof("prof_io1"), _prof("cascade_safel_lite_ctrl6")
_pm = lambda P, k: f"{P[k]:.0f}" if P else "TBD"
frame(s, "Ⅵ. 교사·학생 동시 폐루프를 위한 경량화 (재학습 없음)", "WAM 경량화",
      ["지금 폐루프: 교사(v2 답 생성) 4,129 ms/호출(0.5 s 마다) · 학생 507 ms/틱 · CARLA·평가기 143 ms/틱 → 게임 1 s = 벽시계 21 s",
       "최종 v4HS2 는 답 생성 없이 Qwen 18 층 문맥만 씀 → 문맥 엔진 + 학습 없는 토큰 축소(HiSC·SMVP·Geo3DPruner 방법) 시험"],
      ["교사: 문맥 엔진과 토큰 축소", "학생: 틱 시간 분해와 전처리 경량화"])
text(s, *BL, [
    ("문맥 엔진 (rl/teacher_lite/context_engine.py)", "h"),
    ("18 층까지만 계산(HF 와 cos 1.0) · 같은 크기 영상 묶음 flash 시각 인코더 · 직전 프레임 시각 특징 재사용", "c"),
    ("448×896 × 6 장(3,909 토큰, 최종 교사 ≈ 3,999): HF 1,723 → 442 ms (시각 285 + 18 층 157)", "c"),
    ("학습 없는 토큰 축소 (18 층 입력, 출력은 원래 길이로 복원)", "h"),
] + [(f"{nm}: 18 층 {_RB[c]['ms']:.0f} ms (축소 없음 {_RB['full']['ms']:.0f}), 텍스트 cos {_RB[c]['cos_txt']:.3f} · 영상 cos {_RB[c]['cos_img']:.3f}", "c")
     for nm, c in (("HiSC 형 계층 병합 25 %", "m0.25"), ("HiSC 형 병합 50 %", "m0.5"), ("SMVP 형 시간 중복 제거(τ 0.9)", "t0.9"), ("Geo3D 형 하늘 우선 + 병합 50 %", "m0.5,b0.3")) if c in _RB] + [
    ("판단: 기준 잡음(같은 수식 다른 커널) 영상 cos 0.972 → 25 % 병합만 경계선(−40 ms). 시각 인코더 안 병합(ToMe)은 빨라지지 않고 영상 cos 0.64–0.93 → 버림. 최종 학생으로 재확인 필요", "b")], size=10.5)
rows = [["단계 (ms, 중앙값)", "원래", "기록 끔", "+ 전처리 경량화"]] + \
       [[nm, _pm(P0, k), _pm(P1, k), _pm(P2, k)] for nm, k in (("JPEG 왕복·경로", "jpeg"), ("전처리", "pipe"), ("학생 순전파", "model"), ("metric_info.json 다시 쓰기", "json"), ("시각화 저장 (2 틱마다)", "vis"), ("합계 (교사 호출 틱 제외)", "base"))]
table(s, rows, BR[0], BR[1], BR[2], colw=[2.4, 1.2, 1.2, 1.4], size=10.5, rowh=0.3, hl_col=None)
text(s, BR[0], BR[1] + 2.3, BR[2], 1.7, [
    ("• 기록(시각화·json)은 14 ms 뿐, 병목은 CPU 전처리: JPEG 왕복 6 장 스레드 병렬(비트 동일) + 크기 조정·정규화 GPU(화소 차 평균 0.06, 최대 2/255) → 학생 틱 496 → 206 ms", "c"),
    ("• 같은 설정(병합 + 출발 보조) 6 경로 DS 86.7 → 86.7 (경로별 결과 동일), 벽시계/게임 시간 21 → 15 배. 남은 병목 = 교사 v2 답 생성 4.2 s/호출", "c"),
    ("• 예상: 문맥 교사(442 ms/0.5 s) + 학생 206 ms + CARLA 107 ms/틱 → 게임 1 s = 벽시계 약 7 s. v4HS2(12-09/10)가 오면 실측", "c"),
    ("• 교사 정밀도는 bf16 기준 측정. 서버 fp32 규칙을 따르면 약 2 배 이상 느려짐 → 결정 필요", "c")], size=10.5)
s.notes_slide.notes_text_frame.text = "교사와 학생을 함께 폐루프에 넣기 위해 재학습 없이 줄일 수 있는 것을 정리했습니다. 교사는 답 생성을 없애고 18 층 문맥만 계산해 1회 호출이 4.1 초에서 0.44 초가 되었고, 논문의 토큰 축소 방법은 25 % 병합만 정밀도를 지키며 40 ms 정도 줄였습니다. 학생은 시간이 기록이 아니라 CPU 전처리에 있어, JPEG 병렬과 GPU 전처리로 틱당 496 ms 에서 206 ms 로 줄였고 주행 결과는 그대로였습니다."

# ================================================================== Ⅵ. 50 ms 목표: 교사 bf16 양자화·가지치기 + 학생 주기·CUDA Graph (12-08 추가)
s = _EXTRA["light2"]; W_ = CT["wam"]
_QB = {}
for _t in ("fp32ref", "skip", "sq"):
    _f = f"{_TL}/quant_bench_{_t}.json"
    if os.path.exists(_f): _QB[_t] = {r["variant"]: r for r in json.load(open(_f))["summary"]}
_JB = [json.loads(l) for l in open(os.path.join(R, "..", "rl", "wam_cl", "runs", "joint_bench.jsonl"))] if os.path.exists(os.path.join(R, "..", "rl", "wam_cl", "runs", "joint_bench.jsonl")) else []
def _jb(hz, quant, reduce=0.0, vc=1):
    r = [x for x in _JB if x["hz"] == hz and x.get("quant") == quant and x.get("reduce", 0) == reduce and x.get("vis_compile", 0) == vc]
    return r[-1] if r else None
_J = [("20 Hz eager · 교사 bf16 (원래)", _jb(20, "none", vc=0)), ("10 Hz Graph · 교사 W8A8+컴파일", _jb(10, "lm8nd")),
      ("4 Hz Graph · 〃", _jb(4, "lm8nd")), ("4 Hz Graph · 〃 + 병합 25 %", _jb(4, "lm8nd", 0.25)), ("2 Hz Graph · 〃", _jb(2, "lm8nd"))]
_dsg = lambda h: f"{W_[f'cascade_safel_g{h}_ctrl6']['ds']:.1f}" if f"cascade_safel_g{h}_ctrl6" in W_ else "TBD"
frame(s, "Ⅵ. 교사·학생 동시 50 ms/틱 ─ 교사 양자화 + 학생 주기·CUDA Graph", "WAM 경량화",
      ["한 GPU(3080 Ti)에 교사(Qwen2-VL 18 층 문맥, 0.5 s 마다) + 학생(LaQ-AD) · 폐루프 기록 240 틱 재생 · 틱 = CARLA 20 Hz 한 스텝",
       f"6 경로 DS 10 / 4 / 2 Hz: {_dsg(10)} / {_dsg(4)} / {_dsg(2)} (기준 86.7) → 4 Hz 유지: 틱 평균 248 → 55 ms (2 Hz 44 ms 는 급정거 실패)"],
      ["교사 bf16: 양자화·가지치기 (ms/호출)", "학생 + 교사 동시 실행 (ms/틱)"])
_q = lambda t, v, k, f="{:.0f}": f.format(_QB[t][v][k]) if t in _QB and v in _QB[t] else "-"
rows = [["변형", "시각", "18 층", "합계", "영상 cos"]] + [[nm, _q("fp32ref", v, "vis_ms"), _q("fp32ref", v, "ctx_ms"), _q("fp32ref", v, "total_ms"), _q("fp32ref", v, "cos_img", "{:.3f}")]
        for nm, v in (("fp32 (기준)", "fp32"), ("bf16", "base"), ("+ 시각 컴파일", "viscomp"), ("+ LM W8A8 (down 제외)", "lm8nd"),
                      ("+ LM W8A8 전부", "lm8"), ("시각 SmoothQuant W8A8", "vis8sq50"), ("채택: 컴파일 + LM W8A8", "viscomp+lm8nd"))] + \
       [[nm, _q("skip", v, "vis_ms"), _q("skip", v, "ctx_ms"), _q("skip", v, "total_ms"), _q("skip", v, "cos_img", "{:.3f}") + "*"]
        for nm, v in (("가지치기: LM 블록 2 개", "lmskip2"), ("가지치기: 시각 블록 4 개", "visskip4"))]
table(s, rows, BL[0], BL[1], BL[2], colw=[2.25, 0.75, 0.75, 0.75, 0.95], size=9.5, rowh=0.24, hl_col=None)
text(s, BL[0], BL[1] + 2.7, BL[2], 1.35, [
    ("• cos 는 fp32 18 층 출력 기준. bf16 자체가 영상 cos 0.897 → 컴파일·LM W8A8(int8 텐서코어, torchao)은 그 잡음 안(0.898), 403 → 308 ms", "c"),
    ("• 시각 W8A8 은 SmoothQuant(α 0.5, norm 에 접어 넣음)로도 0.84 → 버림. *가지치기(ShortGPT 블록 영향도)는 bf16 대비 cos: LM 0.58 · 시각 0.70 → 재학습 없이는 불가", "c"),
    ("• LM down_proj 는 활성 외곽값이 커서 bf16 유지 (전부 W8A8 이면 텍스트 cos 0.994)", "c")], size=9.5)
_jv = lambda r, k, f="{:.1f}": f.format(r[k]) if r else "-"
rows = [["설정", "평균", "최대", "교사", "전처리", "학생"]] + [[nm, _jv(r, "avg_ms"), _jv(r, "max_ms", "{:.0f}"), _jv(r, "teacher_ms_per_tick"), _jv(r, "pre_ms_per_tick"), _jv(r, "student_ms_per_tick")] for nm, r in _J]
table(s, rows, BR[0], BR[1], BR[2], colw=[2.45, 0.7, 0.65, 0.75, 0.8, 0.85], size=9.5, rowh=0.27, hl_col=None)
text(s, BR[0], BR[1] + 1.75, BR[2], 2.3, [
    ("• 학생 주기 낮추기 = 정확: 폐루프 디코더는 20 Hz 틱을 시간 뱅크 10 개에 돌려 넣어 각 뱅크가 0.5 s 간격만 봄 → 2·5·10 틱마다만 추론하고 뱅크 번호를 유지하면 추론 틱 출력이 20 Hz 와 비트 동일(240 틱 재생 확인). 사이 틱은 직전 계획 유지(PID 는 매 틱)", "c"),
    ("• CUDA Graph: 프레임 전체(백본·디코더 6 층·뱅크 갱신)를 한 그래프로 → 학생 145 → 76 ms/호출, 출력 비트 동일. 사이 틱 4 ms", "c"),
    ("• 계획을 자차 이동(GPS·나침반 SE(2))만큼 옮기면 오히려 0.4 → 0.9 m 나빠져 쓰지 않음", "c"),
    (f"• 2 Hz(0.5 s 묵힌 계획)는 급정거·보행자 경로에서 충돌(24330 60 → 17, 26406 100 → 36) → DS {_dsg(2)}. 4·10 Hz 는 경로별 점수까지 기준과 같음", "c"),
    ("• 남은 한계: 4 Hz 평균 55 ms(교사 29 · 전처리 11 · 학생 15), 교사 호출 틱만 ~450 ms(동기). 50 ms 아래로는 교사 비동기화(나이 분포 변화) 또는 재학습 필요", "b")], size=10)
s.notes_slide.notes_text_frame.text = "교사와 학생을 한 GPU 에서 함께 돌려 틱당 50 ms 를 목표로 했습니다. 교사는 bf16 에 LM 부분 int8 양자화와 시각 인코더 컴파일로 403 ms 에서 308 ms 로, 정밀도는 bf16 자체 오차 범위 안에 있습니다. 시각 양자화와 블록 가지치기는 재학습 없이는 정밀도가 크게 떨어져 버렸습니다. 학생은 시간 뱅크 구조 덕분에 주기를 낮춰도 출력이 정확히 같고, CUDA Graph 로 한 번 호출이 145 에서 76 ms 가 되었습니다. 2 Hz 학생은 틱 평균 44 ms 이지만 급정거 경로에서 충돌이 늘어 DS 가 68.8 로 떨어졌고, 4 Hz 는 6 경로 점수가 기준과 같으면서 틱 평균 55 ms 입니다. 교사를 부르는 틱만 길어지는 한계가 남아 있습니다."

# ================================================================== 19–20 Q&A, 감사: 양식 그대로
# ================================================================== 영상 슬라이드 (A 형)
s = NEW["data"]
frame(s, "Ⅰ. HD Map 구축 ─ 데이터셋: Sonata DN8 주행 bag 한 개", "HD Map 구축",
      ["2026-11-17 야간·우천 1,946 s 한 번 주행: 지상 교내 도로 770 s (RTK 고정) + 지하주차장 B1–B3 1,176 s (RTK 끊김, 57 %)",
       "6 카메라 JPEG 10 Hz · VLP-32C 10 Hz · RTK-INS 100 Hz · GNSS 5 Hz · CAN, 53 GB (원본 영상은 비공개, 지도·로그만 공개)"],
      ["영상: 6 카메라 + LiDAR + 궤적 (2 배속)"])
video(s, "v1_dataset_6cam", A[0], A[1], 8.45, A[3])
text(s, A[0] + 8.6, A[1], A[2] - 8.6, A[3], [
    ("① 지상 교내 도로", "h"), ("가로등만 있는 야간, 렌즈 빗방울 → 분할 모델 선택(Mapillary)과 야간 노면표시 보류의 원인", "c"),
    ("② 지하 진입 경사로", "h"), ("RTK 가 끊기는 지점. 이후 위치는 LiDAR-IMU SLAM 만으로 이어 감 → 층 분리·경사로 재구성 필요", "c"),
    ("③ 지하주차장 통로", "h"), ("기둥·주차 차량 밀집, 조도 양호. 같은 모양 층(B1·B2)이 반복 → GLIM 층 합침 문제", "c"),
    ("화면 구성", "h"), ("위: cam5·0·1 (앞), cam4·3·2 (뒤) / 아래: 정합 궤적(붉은색 = 지하), VLP-32C 스캔(높이 색), 시각·속도·RTK 상태", "c")], size=12.5)
s.notes_slide.notes_text_frame.text = "지도는 이 bag 하나로 만들었습니다. 야간·우천이고, 절반 이상이 RTK 가 없는 지하주차장이라는 점이 이후 단계 설계를 결정했습니다."

s = NEW["scen"]
frame(s, "Ⅲ. 잔차 강화학습 ─ 시나리오 영상: PID 기본 제어기 vs 제안 정책", "강화학습",
      ["같은 시드에서 위 = PID 기본 제어기, 아래 = 잔차 PPO + occl + rlag (2D 학습 환경을 위에서 본 모습)",
       "가림·튀어나옴·오토바이: PID 는 TTC < 1 s, 제안은 미리 감속 · 공사: PID 충돌, 제안 통과 · 폐쇄: 제안도 교착"],
      ["영상: 8 종 시나리오 연속 (2 배속)"])
video(s, "v4_scenarios_2d", A[0], A[1], 8.45, A[3])
text(s, A[0] + 8.6, A[1], A[2] - 8.6, A[3], [
    ("보는 법", "h"), ("남색 = ego, 붉은색 = 보행자·이륜차, 주황 = 콘, 회색 = 주차·대향차. 흐린 상자 = 가려져 정책·PID 모두 못 봄. 가는 선 = 목표 횡오프셋 y_ref", "c"),
    ("관찰", "h"),
    ("• 가림 물체 옆을 지날 때 제안 정책은 속도를 줄이고 바깥쪽으로 비켜 감 (occl 관측: 가림 깊이·도착 시간)", "c"),
    ("• 공사 구간은 대향 차로로 넘어가 통과", "c"),
    ("• 차로 폐쇄는 대향차가 양보해 서면 ego 도 서는 교착 → 다음 영상", "c")], size=12.5)
s.notes_slide.notes_text_frame.text = "표의 숫자가 실제로 어떤 행동인지 보여 드립니다. 위가 기본 제어기, 아래가 제안 정책입니다."

s = NEW["post"]
frame(s, "Ⅲ. 잔차 강화학습 ─ 교착 영상: occl+rlag vs 진입 이후 보강 (+post)", "강화학습",
      ["위: 대향 차로 진입 후 대향차가 양보해 서자 ego 도 서서 60 s 시간 초과 (공사·폐쇄 실패의 80–96 %)",
       "아래: +post 는 통과 폭 F(녹색)를 관측하고, 틈이 있는데 서 있으면 −0.1 / step → 틈으로 통과"],
      ["영상: 공사 구간 같은 시드 (2 배속)"])
video(s, "v5_post_deadlock", A[0], A[1], 8.45, A[3])
text(s, A[0] + 8.6, A[1], A[2] - 8.6, A[3], [
    ("교착의 구조", "h"), ("대향차: ego 를 보고 양보 정지 → ego: 대향차를 보고 정지. 서로의 정지가 서로의 정지를 정당화 (대기 수익 −42 > 통과 기대 수익, p ≥ 0.53)", "c"),
    ("post 의 효과", "h"), ("멈춤 벌점으로 대기 수익 −102 → 통과가 항상 유리. 5 시드 중 3 개가 교착 탈출 (공사 42–48 %)", "c"),
    ("한계", "h"), ("2 시드는 여전히 교착 → 시드 의존. 기준 운전 시연(BC) 초기화가 다음 단계", "c")], size=12.5)
s.notes_slide.notes_text_frame.text = "실패 분해에서 본 교착이 실제로 어떻게 생기는지, 그리고 post 가 어떻게 푸는지 보여 드립니다."

# ================================================================== CARLA 영상 (A, 새 슬라이드)
s = NEW["carla"]
frame(s, "Ⅳ. CARLA 검증 ─ 폐루프 영상: PID vs 제안 정책, 남은 sim2sim 차이", "CARLA 검증",
      [f"충돌: PID {CR.get('base', {}).get('coll', 0) * 100:.0f} % → 제안 정책 {CR.get('ppo+occl+post+rlag', {}).get('coll', 0) * 100:.1f} % (상자 충돌 기준). 같은 시드에서 PID 는 공사 콘·가림 보행자에 충돌, 정책은 감속·회피",
       f"남은 차이: 정책이 오른쪽으로 밀려 연석에 걸려 서는 시간 초과 {CX.get('ppo+occl+post+rlag', (0, 0))[0] * 100:.0f} % — 2D 학습 환경에 연석이 없음"],
      ["영상: CARLA 국민대 3D 월드 추적 카메라 (2–4 배속)"])
video(s, "v6_carla_rl", A[0], A[1], 8.45, A[3])
text(s, A[0] + 8.6, A[1], A[2] - 8.6, A[3], [
    ("① 공사 구간", "h"), ("PID: 콘 구역으로 진입해 4.4 s 에 충돌. 정책: 감속 후 대향 차로로 비켜 17.5 s 에 통과", "c"),
    ("② 가림 보행자", "h"), ("PID: 주차 차량 뒤 보행자와 충돌. 정책: 가림 영역 앞 사전 감속으로 통과", "c"),
    ("③ 실패 사례", "h"), ("장애물 충돌은 없지만 도로 가장자리로 밀려 연석에 바퀴가 걸려 정지 → 다음 단계: 학습 환경에 연석·도로 경계와 조향 지연 추가", "c")], size=12.5)
s.notes_slide.notes_text_frame.text = "표의 숫자가 실제로 어떤 장면인지 CARLA 에서 같은 시드로 다시 돌린 영상입니다. 성공 장면과 함께 남은 실패 유형도 보여 드립니다."

# ================================================================== Ⅴ. 전체 시나리오 목록
import sys as _sys; _sys.path.insert(0, os.path.join(R, "../rl")); from carla_summary import summarize as _csum
s = NEW["cat"]
frame(s, "Ⅴ. 전체 시나리오 ─ 국민대 캠퍼스에서 논의한 시나리오와 진행 상태", "전체 시나리오",
      ["계획 순서: ① 돌발 → ② 공사 구간 → ③ StradVision 4 문제 캠퍼스판 → ④ 지하주차장 주차 → psim(싱크홀 등)",
       "모두 같은 국민대 HD Map · CARLA 3D 월드, 소나타 DN8 리그(6 카메라, VLP-32C)"],
      ["시나리오 목록 · 환경 · 상태"])
table(s, [["구분", "시나리오", "환경", "상태 / 핵심 결과"],
          ["① 돌발 (5종)", "가림 보행자 · 가림 자전거 · 킥보드 끼어들기 · 보행자 튀어나옴 · 오토바이 횡단", "2D 학습 + CARLA", "완료 (Ⅲ·Ⅳ장, 개선은 다음 장)"],
          ["② 공사 (2종)", "공사 구간(차로 절반 + 대향차 3대) · 차로 폐쇄(작업자·바리케이드)", "2D 학습 + CARLA", "완료 → 하이브리드 계획기로 개선"],
          ["  주차 차량", "갓길 주차 차량 옆 통과 (0.27 m 여유)", "2D 학습 + CARLA", "완료"],
          ["③ SV 문제 1", "단안 3D 거리 편향: 리그(B2D/소나타) × 보정(A/B) × 도로(평지·오르막·내리막·주차장)", "CARLA 캠퍼스", "완료: 보정 불일치가 원인, vcam+보정식 |오차| 1.9 %"],
          ["③ SV 문제 2", "미학습 물체 8종: 경고 트레일러·손수레·낙하 상자·쓰레기통 등", "CARLA 캠퍼스 평지·오르막", "완료: recall ≈ 0, 지면 접점 거리 2–16 %"],
          ["③ SV 문제 3", "차선 검출 약점 탐색: 날씨 6 × 위치, 표본 추출 전략", "CARLA Town05/10HD", "타운 완료 · 캠퍼스판 미실행"],
          ["③ SV 문제 4", "GT/Ignore/BG 규칙: 주차장 밀집 차량 · 기둥 · 킥보드 탑승자", "CARLA 캠퍼스 평지·주차장", "완료: 유해 불일치 9.7 → 0.2 %"],
          ["④ 주차", "Autoware freespace 주차 (지하 B1 칸)", "CARLA 지하주차장", "튜닝 7회, 최종 도착 오차 0.50 m · 8°"],
          ["⑤ 물체 밀집", "주차 행렬·보행자 무리·인도 행인·대향 승합/트럭/버스·작업자·드럼 (dense)", "2D 학습 + CARLA v2", f"완료: CARLA dense {CT['test']['pid']['carla_dense']['sr'] * 100:.0f} → {CT['test']['dense_ft2_s0']['carla_dense']['sr'] * 100:.0f} % (Ⅴ장)"],
          ["⑥ WAM 제어", "졸업 논문 WAM 궤적 추종: B2D PID · 계층 제어 · 잔차 PPO", "CARLA Town03–10 (B2D)", f"완료: 추종 216 회 · 폐루프 6 경로 DS {CT['wam']['b2d_pid_ctrl6']['ds']:.0f} / {CT['wam']['cascade_ctrl6']['ds']:.0f} / {CT['wam']['cascade_res_ctrl6']['ds']:.0f} · 안전 병합 + 출발 보조 {CT['wam']['cascade_safel_ctrl6']['ds']:.0f} (Ⅵ장)"],
          ["psim", "장애물 차량 · 학생 보행자 · 싱크홀 · 주차장 통로", "Autoware psim", "미실행 (지도 완성 후 순서)"]],
      A[0], A[1], A[2], colw=[1.2, 4.6, 1.8, 3.4], size=10, rowh=0.38)
s.notes_slide.notes_text_frame.text = "지금까지 논의한 시나리오 전체와 상태입니다. 강화학습 8종 외에 StradVision 4 문제와 주차도 같은 캠퍼스 지도에서 수행했습니다."

# ================================================================== Ⅴ. StradVision 문제 1·2
s = NEW["p12"]
frame(s, "Ⅴ. 전체 시나리오 ─ StradVision 문제 1·2 (캠퍼스)", "전체 시나리오",
      ["문제 1 단안 거리: 기본 보정(A) Ẑ/Z 1.20–1.24 → 리그 보정(B) 0.94, 경사 영향 < 1 %",
       "문제 2 미학습 물체: HiP-AD recall ≈ 0, 지면 접점 거리 2–16 % vs 크기 사전 27–119 %"],
      ["문제 1 Ẑ/Z  ·  문제 2 평지 / 오르막"])
table(s, [["리그·보정", "평지", "오르막 3.9 %", "내리막 −3.8 %", "주차장"],
          ["B2D · A (학습 리그)", "0.940 (0.99)", "0.945 (1.00)", "0.968 (0.93)", "0.946 (0.99)"],
          ["소나타 · A (기본 보정)", "1.217 (0.66)", "1.228 (0.63)", "1.243 (0.13)", "1.200 (0.83)"],
          ["소나타 · B (리그 보정)", "0.941 (1.00)", "0.948 (0.96)", "0.968 (1.00)", "0.937 (0.99)"],
          ["소나타 vcam + 보정식", "편향 0.0 %", "|오차| 1.9 %", "구간 0.99–1.01", "LOSO 교차검증"]],
      *BL[:3], colw=[2.0, 1.1, 1.1, 1.1, 1.1], size=10.5, rowh=0.42)
text(s, BL[0], BL[1] + 2.2, BL[2], 1.8, [("해석", "h"), ("초점 비 f_sonata / f_b2d ≈ 0.72 → 크기 단서 모델은 0.94 / 0.72 ≈ 1.3 배 과대: 측정 1.22 와 일치", "c"),
      ("배치안: 소나타 카메라 → 학습 화각 가상 카메라(vcam) 크롭 → 그 리그에서 맞춘 거리 보정 1 차식 (리그마다 재보정)", "c")], size=11.5)
table(s, [["물체", "recall@.1", "LiDAR BEV", "지면 접점", "크기 사전"],
          ["승용차 (학습)", "0.75 / 0.81", "0.89 / 1.01 m", "6.3 / 3.1 %", "5.7 / 5.7 %"],
          ["경고 트레일러", "0.56 / 0.21", "0.54 / 0.41 m", "5.9 / 3.4 %", "56 / 57 %"],
          ["푸드 카트", "0.15 / 0.00", "0.55 / 0.51 m", "12 / 11 %", "55 / 55 %"],
          ["손수레", "0.00 / 0.00", "0.57 / 0.56 m", "41 / 51 %", "44 / 218 %"],
          ["낙하 상자", "0.25 / 0.00", "0.30 / 0.23 m", "1.7 / 2.7 %", "119 / 128 %"],
          ["쓰레기통", "0.06 / 0.08", "0.30 / 0.21 m", "2.8 / 3.0 %", "47 / 46 %"],
          ["플라스틱 탁자", "0.08 / 0.02", "0.30 / 0.38 m", "16 / 7.6 %", "37 / 35 %"],
          ["건초 더미", "0.06 / 0.00", "0.42 / 0.40 m", "2.9 / 9.3 %", "27 / 27 %"]],
      *BR[:3], colw=[1.6, 1.1, 1.3, 1.1, 1.1], size=10, rowh=0.36)
text(s, BR[0], BR[1] + 3.3, BR[2], 0.7, [("거리 = |dZ|/Z. 지면 접점(geo)은 손수레처럼 바닥이 안 보이는 물체만 실패 → LiDAR 자동 라벨로 학습 데이터 확보가 현실적", "c")], size=11)

# ================================================================== Ⅴ. StradVision 문제 3·4
s = NEW["p34"]
frame(s, "Ⅴ. 전체 시나리오 ─ StradVision 문제 3·4", "전체 시나리오",
      ["문제 3 차선 약점: F1 분산 48 % 가 위치 × 날씨 상호작용, 시간적 불일치 추출 정밀도 1.00 (2 %)",
       "문제 4 라벨 규칙: GT/Ignore/BG 3 단계가 유해 불일치를 50–70 배 줄임 (주차장 9.7 → 0.2 %)"],
      ["문제 3 표본 추출  ·  문제 4 라벨 일치도"])
table(s, [["추출 방법", "2 % 예산", "5 %", "10 %", "30 %"],
          ["무작위", "0.09 / 17 %", "0.10 / 30 %", "0.10 / 45 %", "0.10 / 70 %"],
          ["메타데이터 층화", "0.08 / 13 %", "0.09 / 27 %", "0.09 / 38 %", "0.08 / 64 %"],
          ["낮은 확신도", "1.00 / 5 %", "0.70 / 30 %", "0.47 / 55 %", "0.26 / 85 %"],
          ["시간적 불일치", "1.00 / 8 %", "0.93 / 35 %", "0.62 / 57 %", "0.29 / 82 %"],
          ["조합 + 시간 NMS", "0.34 / 45 %", "0.16 / 50 %", "0.26 / 50 %", "0.28 / 88 %"]],
      *BL[:3], colw=[1.7, 1.1, 1.1, 1.1, 1.1], size=10.5, rowh=0.4)
text(s, BL[0], BL[1] + 2.55, BL[2], 1.45, [("캠퍼스판 (미실행)", "h"), ("국민대 경로 × 날씨 6 × 시간대 × 구간(평지·경사·주차장 진입·지하). 지하 주차칸 선을 차선으로 오인, 경사 정점에서 먼 차선 소실이 후보", "c")], size=11.5)
table(s, [["지표", "Town05", "캠퍼스 평지", "주차장"],
          ["가시율 < 0.5 비율", "30 %", "58 %", "68 %"],
          ["이진 정책 유해 불일치", "9.0 %", "13.7 %", "9.7 %"],
          ["GT/Ignore/BG 정책", "0.1 %", "0.2 %", "0.2 %"],
          ["보행자 LiDAR ≥ 10 점 거리", "40 m", "10 m", "20 m"],
          ["카메라 가림 · LiDAR ≥ 10 점 (차)", "3.9 %", "3.9 %", "8.5 %"],
          ["보행자 사지 상자 밖 > 5 %", "—", "81 %", "66 %"]],
      *BR[:3], colw=[2.6, 1.1, 1.2, 1.1], size=10.5, rowh=0.38)
text(s, BR[0], BR[1] + 2.8, BR[2], 1.2, [("규칙: 가시율 < 30 % → Ignore, 킥보드 + 사람 → 이륜차 상자 하나. 32 ch LiDAR 점 수 규칙은 차량에만 (보행자는 15 m 부터 10 점 미만)", "c")], size=11)

# ================================================================== Ⅴ. 지하주차장 주차
s = NEW["park"]
PK = []
for i in range(1, 8):
    f_ = os.path.join(R, f"../logs/carla_park{i}.csv")
    if os.path.exists(f_):
        rr = list(csv.DictReader(open(f_)))
        if rr: PK.append((i, float(rr[-1]["t"]), rr[-1]["scenario"], float(rr[-1]["goal_dist"]), float(rr[-1]["goal_dyaw_deg"])))
frame(s, "Ⅴ. 전체 시나리오 ─ Autoware 지하주차장 주차", "전체 시나리오",
      ["주차장 Lanelet2 지도 + Autoware freespace 계획기 (CARLA 지하 B1): 통로 주행 → 주차칸 진입",
       f"튜닝 {len(PK)}회: 교착 원인을 하나씩 제거해 최종 도착 오차 {PK[-1][3]:.2f} m · {abs(PK[-1][4]):.0f}° (Autoware 기본 도착 판정 0.5 m)" if PK else "결과 없음"],
      ["왼쪽: 실행별 결과 · 오른쪽: 막힌 원인과 조정"])
table(s, [["실행", "경과", "단계", "목표 거리", "방위 오차"]] + [[f"#{i}", f"{t:.0f} s", sc, f"{g:.2f} m", f"{abs(y):.0f}°"] for i, t, sc, g, y in PK],
      *BL[:3], colw=[0.8, 1.0, 1.2, 1.2, 1.2], size=11, rowh=0.42)
text(s, *BR, [
    ("주행 가능 영역", "h"), ("통로 차선만으로는 회전 때 차 모서리가 밖으로 나가 정지점 생성 → 정적 주행 영역 확장", "c"),
    ("전진→후진 전환", "h"), ("CARLA 제어가 0.5–0.8 m 옆으로 벗어난 채 멈춰 다음 구간으로 안 넘어감 → 도착 판정 거리 완화", "c"),
    ("후진 추종", "h"), ("5 km/h 후진에서 0.8 m · 16° 어긋남 → freespace 속도 하향", "c"),
    ("경사로", "h"), ("B1↔B2 경사로 30–40 % → 종방향 PID 피치 보상 상한(0.1 rad) 확장, 원시 피치 사용", "c"),
    ("남은 과제", "h"), ("방위 오차 6–17° → 주차칸 정렬 후 재진입(전후 반복) 또는 잔차 RL (계획: PID 위 잔차, 사용자 모델 대기)", "c")], size=11.5)

# ================================================================== Ⅴ. 성능 개선: 하이브리드
s = NEW["hyb"]
def _hj(name, c):
    f_ = os.path.join(R, f"../rl/runs_v6/{name}/hybrid_eval_c{c}.json")
    return json.load(open(f_)) if os.path.exists(f_) else None
def _ej(name):
    f_ = os.path.join(R, f"../rl/runs_v6/{name}/eval.json")
    return json.load(open(f_)) if os.path.exists(f_) else None
RD = "ppo+dr+occl+post+rlag+road_s1"; H30, H10, E_old, E_rd = _hj(RD, 30), _hj(RD, 10), _ej("ppo+occl+post+rlag_s1"), _ej(RD)
FT = "ppo+dr+ft+occl+perc+post+rlag+road_s0"; HF = _hj(FT, "30_perc_cap")
CS = {k: _csum(os.path.join(R, f"../logs/{k}")) for k in ("carla_rl", "carla_rl_shield", "carla_rl_road", "carla_rl_hybrid", "carla_rl_final", "carla_rl_final_bikefix")}
def _c(d, fam, key="sr"): v = CS.get(d, {}).get(fam); return f"{v[key] * 100:.1f}" if v else "진행 중"
def _hsr(H, k): return f"{H['res'][k].get('ok', 0) / H['n'] * 100:.0f}" if H else "-"
hy_c = next((f for f in CS.get("carla_rl_hybrid", {}) if f.startswith("hybrid30")), None); fn_c = next(iter(CS.get("carla_rl_final", {})), None); fb_c = next(iter(CS.get("carla_rl_final_bikefix", {})), None)
frame(s, "Ⅴ. 성능 개선 ─ 연석 재학습 + 공사 구역 규칙 계획기", "성능 개선",
      ["원인: 학습 도로에 연석 없음 → CARLA 연석 정지 34 %, 공사·폐쇄는 틈 판단 + 콘 인지 10 m 한계",
       "개선: 연석·조향 무작위화 재학습 + 공사 구역 규칙 계획기 + LiDAR 콘 30 m + 경계 보호"],
      ["2D 성공률  ·  CARLA 폐루프 (%)"])
rows = [["시나리오", "기존", "재학습", "하이브리드 10 m", "하이브리드 30 m", "최종 (인지 오차)"]]
for k, kn in KN:
    rows.append([kn, f"{E_old[k]['sr'] * 100:.0f}" if E_old else "-", f"{E_rd[k]['sr'] * 100:.0f}" if E_rd else "-", _hsr(H10, k), _hsr(H30, k), _hsr(HF, k)])
rows.append(["평균", f"{sum(E_old[k]['sr'] for k, _ in KN) / len(KN) * 100:.1f}" if E_old else "-", f"{sum(E_rd[k]['sr'] for k, _ in KN) / len(KN) * 100:.1f}" if E_rd else "-",
             f"{H10['sr'] * 100:.1f}" if H10 else "-", f"{H30['sr'] * 100:.1f}" if H30 else "-", f"{HF['sr'] * 100:.1f}" if HF else "-"])
table(s, rows, *BL[:3], colw=[1.6, 0.8, 0.8, 1.05, 1.05, 1.15], size=10, rowh=0.37, hl_col=5)
crow = [["구성", "성공", "충돌", "시간 초과", "CARLA 접촉"],
        ["PID 기본 제어기", _c("carla_rl", "base"), _c("carla_rl", "base", "coll"), _c("carla_rl", "base", "timeout"), _c("carla_rl", "base", "contact")],
        ["기존 +post", _c("carla_rl", "ppo+occl+post+rlag"), _c("carla_rl", "ppo+occl+post+rlag", "coll"), _c("carla_rl", "ppo+occl+post+rlag", "timeout"), _c("carla_rl", "ppo+occl+post+rlag", "contact")],
        ["기존 +post + 경계 보호", _c("carla_rl_shield", "ppo+occl+post+rlag"), _c("carla_rl_shield", "ppo+occl+post+rlag", "coll"), _c("carla_rl_shield", "ppo+occl+post+rlag", "timeout"), _c("carla_rl_shield", "ppo+occl+post+rlag", "contact")],
        ["재학습 (연석·무작위화)", _c("carla_rl_road", "ppo+dr+occl+post+rlag+road"), _c("carla_rl_road", "ppo+dr+occl+post+rlag+road", "coll"), _c("carla_rl_road", "ppo+dr+occl+post+rlag+road", "timeout"), _c("carla_rl_road", "ppo+dr+occl+post+rlag+road", "contact")],
        ["하이브리드 30 m + 보호", *(([_c("carla_rl_hybrid", hy_c, k) for k in ("sr", "coll", "timeout", "contact")]) if hy_c else ["진행 중"] * 4)],
        ["최종: + 인지 오차 · 가림 제한", *(([_c("carla_rl_final", fn_c, k) for k in ("sr", "coll", "timeout", "contact")]) if fn_c else ["진행 중"] * 4)],
        ["최종 + 자전거 발동 기준 수정", *(([_c("carla_rl_final_bikefix", fb_c, k) for k in ("sr", "coll", "timeout", "contact")]) if fb_c else ["진행 중"] * 4)]]
table(s, crow, *BR[:3], colw=[2.5, 0.85, 0.85, 1.0, 1.0], size=10, rowh=0.33, hl_col=None)
text(s, BR[0], BR[1] + 2.75, BR[2], 1.3, [("구조", "h"), ("인지(HiP-AD + LiDAR 콘 30 m) → 공사 구역: 규칙 계획기(틈 판단·추적 기억·정지 곡선) / 그 밖: 잔차 PPO + 가림 속도 제한·서행 진입 → PID → 도로 경계 보호", "c"),
      ("인지 오차: 지연 0.1 s, 거리² 누락(시간 상관), 거리 σ 2 %, 횡 σ 0.15 m. 시간 초과에 TTC·이격 판정 미달 포함", "c"),
      ("자전거 발동 기준 수정: 자전거가 실제로 ego 차로를 가로지르는 점(기존보다 5.7 m 앞) 기준으로 바로잡음 → 가림 자전거 70 → 97 %. 2D '최종' 열도 수정 기준", "c")], size=10.5)
s.notes_slide.notes_text_frame.text = "성공률이 낮았던 원인을 분해하고, 학습 환경과 구조를 바꿔 개선한 결과입니다."

cp_ = prs.core_properties; cp_.author = ""; cp_.last_modified_by = ""; cp_.title = "Kookmin campus HD map and residual RL / WAM control"
out = os.path.join(R, "ppt_build/static.pptx" if STATIC else "kookmin_hdmap_rl_presentation.pptx"); prs.save(out); print("saved", out, len(prs.slides), "slides")
