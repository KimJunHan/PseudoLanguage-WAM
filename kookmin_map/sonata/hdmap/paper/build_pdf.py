"""단계별 결과 PDF (논문 그림·표 자료집).  호스트에서: python3 sonata/hdmap/paper/build_pdf.py
입력: figs/*.png (make_figures.py, fig9_carla.py), stats.json, stats_carla.json → kookmin_hdmap_stages.pdf"""
import csv, glob, re, json, os
from statistics import mean as _mean
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether, CondPageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PImage

D = os.path.dirname(os.path.abspath(__file__)); F = f"{D}/figs"
pdfmetrics.registerFont(TTFont("NG", f"{D}/fonts/NanumGothic.ttf")); pdfmetrics.registerFont(TTFont("NGB", f"{D}/fonts/NanumGothicBold.ttf"))
pdfmetrics.registerFontFamily("NG", normal="NG", bold="NGB", italic="NG", boldItalic="NGB")
S = json.load(open(f"{D}/stats.json")); C = json.load(open(f"{D}/stats_carla.json"))
c13, c14 = C["logs/drive13.csv"], C["logs/drive14.csv"]
SC = json.load(open(f"{D}/stats_scen.json")) if os.path.exists(f"{D}/stats_scen.json") else None   # S8–S9 (fig10_scenarios.py)

st = dict(
    title=ParagraphStyle("t", fontName="NGB", fontSize=16, leading=22, alignment=TA_CENTER, spaceAfter=4),
    sub=ParagraphStyle("s", fontName="NG", fontSize=9, leading=13, alignment=TA_CENTER, textColor=colors.HexColor("#555555")),
    h1=ParagraphStyle("h1", fontName="NGB", fontSize=12.5, leading=17, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1b3a5c")),
    h2=ParagraphStyle("h2", fontName="NGB", fontSize=10, leading=14, spaceBefore=6, spaceAfter=3),
    body=ParagraphStyle("b", fontName="NG", fontSize=9, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=4),
    cap=ParagraphStyle("c", fontName="NG", fontSize=8.2, leading=12, alignment=TA_JUSTIFY, textColor=colors.HexColor("#222222"), spaceBefore=3, spaceAfter=8),
    cell=ParagraphStyle("cell", fontName="NG", fontSize=8, leading=11),
    cellb=ParagraphStyle("cellb", fontName="NGB", fontSize=8, leading=11),
    small=ParagraphStyle("sm", fontName="NG", fontSize=7.6, leading=10.5, textColor=colors.HexColor("#444444")),
)
W = A4[0] - 36 * mm

def fig(name, caption, width=W):
    im = PImage.open(f"{F}/{name}.png"); h = width * im.size[1] / im.size[0]
    return KeepTogether([Image(f"{F}/{name}.png", width=width, height=h), Paragraph(caption, st["cap"])])

def table(rows, widths, head=True):
    data = [[Paragraph(str(c), st["cellb"] if (head and i == 0) else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black) if head else ("LINEBELOW", (0, 0), (-1, 0), 0, colors.white),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f3f5") if head else colors.white)]))
    return t

P = lambda t: Paragraph(t, st["body"])
H1 = lambda t: Paragraph(t, st["h1"]); H2 = lambda t: Paragraph(t, st["h2"])
sl, al, mp, lb, sg, dr = S["slam"], S["slam"]["align"], S["map"], S["labels"], S["seg"], S["drivable_m2"]
n_lab = sum(lb.values())
ug = sl["underground_intervals_s"]

story = [Paragraph("캠퍼스 주행 데이터 기반 HD 지도 자동 구축", st["title"]),
         Paragraph("단계별 결과 자료 (SLAM → 정합 → 3D 자동 라벨 → RGB 의미 분할 → 벡터 지도 → Lanelet2 → 시뮬레이션 검증 → 시나리오·강화학습 → 인지 실험)", st["sub"]),
         Paragraph("국민대학교 캠퍼스, Sonata 시험 차량 bag 2026-11-17 18:00 (야간·우천) · 작성 2026-11-20, S7-2·S8–S9 추가 2026-11-30", st["sub"]), Spacer(1, 8)]

story += [H1("개요"),
          P("이 문서는 Sonata 시험 차량이 국민대학교 캠퍼스를 주행하며 기록한 ROS 2 bag 하나로부터 자율주행용 HD 지도를 자동으로 만드는 과정의 "
            "각 단계 결과를 논문에 바로 쓸 수 있도록 정리한 것이다. 각 그림은 벡터 PDF와 300 dpi PNG로 <font face='NGB'>sonata/hdmap/paper/figs/</font>에 따로 저장되어 있고, "
            "본문의 수치는 같은 폴더의 <font face='NGB'>stats.json</font>, <font face='NGB'>stats_carla.json</font>에서 그대로 가져왔다."),
          fig("fig1_pipeline", "<b>Fig. 1.</b> 파이프라인 구성. S1–S2는 기하(위치·점군), S3–S4는 의미(라벨), S5–S7은 지도 생성과 활용 단계이다. "
              "모든 단계는 사람의 수작업 라벨 없이 bag 하나와 공개 정사영상만으로 실행된다."),
          table([["항목", "내용"],
                 ["주행 데이터", f"ROS 2 bag 27개 mcap, 53 GB, 길이 {sl['duration_s']:.0f} s, 2026-11-17 18:00 녹화 (야간, 비)"],
                 ["센서", "Velodyne VLP-32C LiDAR, 카메라 6대 (360°, 60° 간격, 압축 영상), ARNTEK RTK-INS (GNSS+IMU), CAN"],
                 ["주행 구간", f"지상 캠퍼스 도로 + 지하 주차장 (RTK 고정해 끊김으로 자동 분리, {ug[0][0]}–{ug[0][1]} s, {ug[1][0]}–{ug[1][1]} s)"],
                 ["좌표계", "EPSG:5186 (Korea 2000 / Central Belt 2010). 그림 좌표는 E-199000, N-556000 m"],
                 ["주요 도구", "GLIM (LiDAR-IMU SLAM, glim_ext GNSS), Patchwork++, Mask2Former Swin-L (Mapillary Vistas), Lanelet2, Autoware Universe, CARLA 0.9.15"]],
                [30 * mm, W - 30 * mm]),
          Spacer(1, 6)]

story += [PageBreak(), H1("S1–S2. LiDAR-IMU SLAM과 좌표 정합"),
          P(f"GLIM으로 LiDAR-IMU 오도메트리와 서브맵 최적화를 수행하고, RTK-INS 위치를 GNSS 사전정보로 넣었다. 전체 {sl['frames']:,} 프레임, 서브맵 840개가 만들어졌다. "
            f"이후 RTK 고정해(fixed) 위치와 시각을 맞춘 {al['n_pairs']:,} 쌍으로 SE(3) 정합(Umeyama)을 구해 궤적과 점군을 EPSG:5186으로 옮겼다. "
            f"정합 잔차는 RMSE {al['rmse']:.3f} m (수평 {al['rmse_xy']:.3f} m, 수직 {al['rmse_z']:.3f} m), p95 {al['p95']:.3f} m이다."),
          P(f"지하 주차장 구간은 RTK 고정해가 3 s 이상 끊긴 구간(앞뒤 2 s 여유)으로 자동 판정했다. 전체 프레임의 {sl['underground_frac']*100:.0f}%가 지하이며, "
            "지상과 지하가 BEV에서 겹치므로 이후 지도 단계는 지상 구간만 사용했다. 지하 주차장 지도는 향후 작업으로 남겼다."),
          fig("fig2_slam_georef", f"<b>Fig. 2.</b> (a) 정합된 GLIM 궤적과 RTK-INS 궤적. 파랑은 지상, 빨강은 지하 주차장 구간이다. "
              f"(b) 지상 구간에서 RTK 고정해와 시각을 맞춘 {sl['rtk_pairs']:,} 프레임의 3차원 위치 오차. RMSE {sl['rmse']:.3f} m, 중앙값 {sl['median']:.3f} m, p95 {sl['p95']:.3f} m. "
              "시작 직후의 큰 오차는 GNSS 사전정보가 들어가기 전(기준선 30 m 미만) 구간이다. 분홍 영역은 RTK가 없는 지하 구간이다."),
          fig("fig3_georef_map", f"<b>Fig. 3.</b> 지상 구간 정합 점군(0.05 m voxel, {mp['points']/1e6:.1f}M 점, {mp['extent_m'][0]:.0f} × {mp['extent_m'][1]:.0f} m)의 지면 BEV. "
              f"(a) 지면 점 평균 반사 강도. (b) 지면 높이(타원체고, {mp['z_ground_range'][0]:.0f}–{mp['z_ground_range'][1]:.0f} m). 캠퍼스의 약 29 m 고저차가 그대로 재현된다.")]

story += [PageBreak(), H1("S3. 3D 자동 라벨링"),
          P("지상 구간 스캔(2스캔마다 1개)마다 Patchwork++로 지면을 분리했다. 지면 점 중 반사 강도가 2 m 거리 구간별 중앙값보다 MAD의 3배 이상 높은 점은 노면표시로, "
            "비지면 점은 지면 위 높이에 따라 0.5 m 미만 저물체(연석·턱), 0.5–3 m 물체(차량·사람·수목), 3 m 초과 높은 구조물로 나누었다. "
            "라벨된 스캔을 정합 궤적으로 누적하고 0.05 m voxel마다 다수결로 최종 클래스를 정했다."),
          fig("fig4_labels", f"<b>Fig. 4.</b> 3D 자동 라벨 결과(총 {n_lab/1e6:.1f}M voxel). (a) 0.15 m 셀별 다수 클래스. (b) 교차로 확대. "
              "도로 위 파란 줄무늬는 통과 차량의 궤적이다. (c) 클래스별 voxel 수. 노면표시 클래스는 이 캠퍼스 도로에 차선 도색이 거의 없고 "
              "LiDAR 링 패턴이 섞여 신뢰도가 낮으므로, 차선 추출은 데이터가 더 쌓인 뒤 수행하기로 했다."),
          table([["클래스", "voxel 수", "비율"]] + [[k, f"{v:,}", f"{v / n_lab * 100:.1f}%"] for k, v in lb.items()], [55 * mm, 35 * mm, 25 * mm])]

story += [PageBreak(), H1("S4. RGB 의미 분할과 BEV 도로 투표"),
          P(f"LiDAR만으로는 아스팔트 도로와 보도·광장 같은 보행 공간이 높이 차이 없이 이어지는 곳을 구분하기 어렵다. 이를 위해 카메라 6대 영상 {sg['images']:,}장(카메라당 1 Hz, 지상 구간)을 "
            "Mapillary Vistas로 학습된 Mask2Former(Swin-L)로 분할했다. Cityscapes 모델은 이 야간·우천 영상에서 도로를 거의 찾지 못했다. "
            "도로 계열(도로, 노면표시, 횡단보도, 맨홀, 서비스 차로, 주차 공간)과 비도로 계열(보도, 연석, 보행 구역, 자전거 도로, 식생, 건물 등)로 묶었다."),
          P("각 영상의 노출 중간 시각에 맞춰 GLIM 포즈를 보간하고, 0.2 m 지면 셀을 영상에 투영해 셀마다 도로·비도로 표를 모았다. "
            "지면보다 0.5 m 이상 높은 물체로 깊이 버퍼를 만들어 가려진 셀은 투표에서 뺐다."),
          fig("fig5_rgb_seg", f"<b>Fig. 5.</b> (a) 야간·우천 영상과 분할 결과(초록이 도로). (b) 지면 셀의 도로 득표율. 투표가 있는 셀은 {sg['cells_with_votes']:,}개(0.2 m)이고, "
              "초록은 차량 주행 도로, 빨강은 보도·광장·주차장 주변 보행 공간이다.")]

story += [PageBreak(), H1("S5. 벡터 지도: 주행 가능 영역과 도로 경계"),
          P("주행 가능 영역은 다음 순서로 정의했다. (1) LiDAR 지면 셀 중 장애물 셀과 급경사(경사 0.35 이상)를 제외하고 주행 궤적과 연결된 영역. "
            "(2) 그중 RGB 도로 득표율 0.45 이상이고 표가 3개 이상인 셀만 남김. (3) 차량 폭보다 좁은 통로를 없애기 위해 지름 2 m 원판으로 열림 연산. "
            "지나가던 차량은 다른 시각에 그 아래 지면이 관측되므로, 지면 관측이 있는 셀은 장애물로 보지 않았다. (4) 주차된 차량 아래 지면은 관측되지 않으므로, 차량 크기(3–120 m², 높이 0.3–2.3 m)의 정지 물체가 도로에 붙어 있으면 주차 차로로 보고 도로에 포함."),
          table([["버전", "규칙", "면적 [m²]"],
                 ["v2", "LiDAR 연결성만", f"{dr['v2']:,.0f}"],
                 ["v3", "+ RGB 도로 확인, 2 m 폭 필터", f"{dr['v3']:,.0f}"],
                 ["v4 (최종)", "+ 주차 차로 포함", f"{dr['v4']:,.0f}"]], [28 * mm, 90 * mm, 30 * mm]),
          Spacer(1, 5),
          fig("fig6_drivable", "<b>Fig. 6.</b> 정사영상 위의 주행 가능 영역 변화. Z1은 원형 화단이 있는 광장으로, LiDAR만 쓴 v2에서는 도로와 높이가 같아 주행 가능으로 잡혔지만 "
              "RGB 확인 후 제거되었다. Z2는 교차로로, v2에 포함된 보도 띠가 v3부터 빠진다. v4는 주차 차량이 있던 도로 가장자리를 되살린다.")]

rb = S["boundaries"]
story += [PageBreak(), H1("S6. Lanelet2 경계 보정"),
          P(f"주행 가능 영역의 외곽선을 도로 경계로 추출하고 종류를 나누었다. 지면 높이 단차가 있는 연석 {rb.get('curb', 0)}개, 장애물 가장자리 {rb.get('obstacle', 0)}개, "
            f"높이 차 없이 RGB로만 갈린 경계 {rb.get('flat', 0)}개이다. 기존 Lanelet2 지도(RTK-INS 궤적과 정사영상으로 만든 차로 60개)의 오른쪽 경계 노드를 "
            "법선 방향으로 가장 가까운 연석선까지 옮기되, 다음 제약을 두었다."),
          table([["제약", "값", "목적"],
                 ["대상 경계", "연석(높이 단차)만", "장애물·주차 차량 가장자리에 끌려가는 것 방지"],
                 ["차로 폭", "2.8–4.5 m", "반대쪽 경계까지 폭이 비정상이 되지 않게"],
                 ["이동량", "≤ 2.5 m, 평활 곡선에서 0.5 m 이상 튀는 노드 제외", "잡음 제거"],
                 ["지지율", "노드의 50% 이상이 연석과 대응", "근거가 부족한 경계는 유지"],
                 ["끝점", "공유·끝 노드 고정, 양 끝으로 갈수록 0으로 감쇠", "교차로 연결 보존"]], [28 * mm, 62 * mm, W - 90 * mm]),
          Spacer(1, 5),
          P(f"제약 없이 보정한 1차 결과에서는 12개 차로의 폭이 1.1–2.2 m로 줄어드는 과보정이 생겼다. 제약을 둔 최종 결과에서는 60개 경계 중 {S['lanelet_moved']}개만 이동했고"
            "(이동 경계의 중앙 오프셋 0.41 m), 60개 차로가 모두 유효한 다각형이며 폭은 2.93–4.44 m(중앙값 3.50 m)이다. "
            "Lanelet2 라우팅 그래프는 보정 전과 같다(경로 r5_fwd→r7a_bwd 존재, 도달 가능한 차로 쌍 281/462)."),
          fig("fig7_boundaries_lanelet", "<b>Fig. 7.</b> (a) 종류별 도로 경계와 Lanelet2 차로 경계. (b), (c) 경계 보정 예. 파란 점선은 보정 전, 초록은 보정 후 오른쪽 경계, 주황은 LiDAR 연석선이다.")]

hm = S["hipad_map"]
story += [PageBreak(), H1("S7. 지도 활용: HiP-AD 지도와 CARLA·Autoware 검증"),
          P("완성된 벡터 지도와 Lanelet2를 Bench2Drive 형식 지도(b2d_map_infos.pkl)로 변환해 HiP-AD 학습·평가에 쓸 수 있게 했다. "
            f"차로 중심선 {hm.get('Center', 0)}개, 실선 경계 {hm.get('Solid', 0)}개, 점선 {hm.get('Broken', 0)}개, 연석 {hm.get('Curb', 0)}개, 기타 노면표시 {hm.get('Marking', 0)}개이다. "
            "프레임 단위 학습 정보(카메라 내부·외부 파라미터, ego 포즈, 경로 명령점)도 같은 형식으로 생성할 수 있지만, 이 bag은 태양 고도 -14.5 ~ -8.3°의 야간이라 GT 라벨링에서 제외했다."),
          fig("fig8_hipad_map", "<b>Fig. 8.</b> HiP-AD가 읽는 Bench2Drive 형식 지도. r4, r9처럼 주행하지 않은 도로는 정사영상 기반 차로만 있고 연석은 없다.", width=W * 0.82),
          P("보정한 Lanelet2를 CARLA 국민대 월드(평지 OpenDRIVE + 정육면체 건물)와 Autoware에 설치하고 정·역방향 두 경로를 자율주행했다. "
            "위치추정은 CARLA 참값, 횡제어는 MPC, 최고 속도는 3 m/s이며, 이 실험의 차량 제어는 HiP-AD가 아니라 Autoware가 담당한다. "
            "역방향 경로는 경계가 보정된 차로 두 개(r5_bwd, J6 연결 차로)를 지난다."),
          table([["항목", "정방향 r5_fwd→r7a_bwd", "역방향 r7a_fwd→r5_bwd"],
                 ["결과", "도착", "도착"],
                 ["주행 거리", f"{c13['length_m']:.0f} m", f"{c14['length_m']:.0f} m"],
                 ["평균 속도", f"{c13['speed_mean']:.2f} m/s", f"{c14['speed_mean']:.2f} m/s"],
                 ["차로 중심 편차 평균 / p95 / 최대", f"{c13['lane_dev_mean']:.2f} / {c13['lane_dev_p95']:.2f} / {c13['lane_dev_max']:.2f} m", f"{c14['lane_dev_mean']:.2f} / {c14['lane_dev_p95']:.2f} / {c14['lane_dev_max']:.2f} m"],
                 ["계획 궤적 편차 p95 / 최대", f"{c13['traj_dev_p95']:.2f} / {c13['traj_dev_max']:.2f} m", f"{c14['traj_dev_p95']:.2f} / {c14['traj_dev_max']:.2f} m"]],
                [52 * mm, (W - 52 * mm) / 2, (W - 52 * mm) / 2]),
          Spacer(1, 5),
          fig("fig9_carla_drive", "<b>Fig. 9.</b> 보정 지도로 CARLA·Autoware 자율주행한 궤적(색은 속도). 초록 원은 출발, 빨간 별은 도착 지점이다. "
              "차로 중심 편차 최대값은 반경 7 m 안팎의 급회전 구간에서 순간적으로 나온 값이다.")]

GR = json.load(open(f"{D}/stats_grade.json")) if os.path.exists(f"{D}/stats_grade.json") else None   # _grade_stats.py, fig14_grade.py (컨테이너)
if GR:
    gt3 = lambda k: (GR[k]["hist"]["3-6"] + GR[k]["hist"]["6-10"] + GR[k]["hist"][">10"]) * 100
    grow = [["구간", "lanelet", "표본 (1 m)", "중앙값 [%]", "p90 [%]", "p99 [%]", "3 % 넘는 길이", "바닥 높이 z"]]
    for k, nmk in [("campus", "교내 도로"), ("B1_floor", "B1 통로"), ("B2_floor", "B2 통로"), ("B3_floor", "B3 통로"),
                   ("B1_ramp", "교내↔B1 경사로"), ("B2_ramp", "B1↔B2 경사로"), ("B3_ramp", "B2↔B3 경사로")]:
        r = GR[k]; grow.append([nmk, r["n_ll"], f"{r['samples']:,}", f"{r['median']:.1f}", f"{r['p90']:.1f}", f"{r['p99']:.1f}", f"{gt3(k):.0f} %",
                                f"{r['floor_z']:.2f} m" if "floor_z" in r else "–"])
    story += [PageBreak(), H1("S7-2. 3D 높이와 경사도: 교내 도로와 지하주차장"),
              P("CARLA 3D 월드(Kookmin_carla_3d)와 다층 Autoware 지도(Kookmin_campus_garage)의 높이는 모두 같은 기준을 쓴다: "
                "S2에서 정합한 점군·궤적의 타원체고에서 광장 원점 노면 타원체고(136.502 m)를 뺀 값이다(광장 노면 = 0 m). 경사도는 이 높이에서 계산했다."),
              H2("교내 도로 높이"),
              P("• <b>노면 높이</b>: 주행 궤적 점마다 반경 2 m 안, 궤적 높이 -3 … -0.5 m 사이 LiDAR 점의 중앙값을 차 바로 밑 노면 높이로 잡았다(slam/preprocess.py). "
                "Lanelet2 노드의 ele는 가장 가까운 궤적점의 노면 높이이다(map/tools/make_lanelet2.py --ground)."),
              P("• <b>주행하지 않은 도로</b>: r4 동쪽 고리는 점군·bag이 없어 원래 값이 평탄하다가 2 m 만에 10 m 떨어지는 절벽이었다. "
                "양 끝 실측 높이(8.55 m, -0.01 m) 사이를 호 길이에 비례한 일정 경사로 바꿨다(s7_lanelet/fix_r4_height.py)."),
              P("• <b>CARLA 도로·지면</b>: OpenDRIVE 도로의 elevationProfile은 교내 lanelet 중심선 z를 선형 보간한 높이장을 5 m 간격 3차 Hermite로 넣었다. "
                "도로 밖 땅은 점군 DEM(1 m 칸 최저점 → 3×3 중앙값 → 21 m 열림 연산으로 건물·나무 제거 → 가우시안 σ 3 m)이고, "
                "차선 3 m 안은 차선 높이 - 0.15 m, 8 m 밖은 DEM, 그 사이는 섞었다(s9_carla3d/make_carla_3d.py). "
                "중심선만으로 높이장을 만들면 차선 사이 먼 곳이 삼각형으로 이어져 실제로 없는 경사(최대 130 %)가 생겼다."),
              H2("지하주차장 B1–B3 높이"),
              P("• <b>층 분리</b>: GLIM 전역 최적화는 모양이 같은 층들을 같은 높이로 합쳐 버린다. 그래서 경사로 구간에서만 INS 수직속도 적분(-v<sub>d</sub>의 시간 적분, "
                "바퀴속도 × 피치와 일치하는지 확인)으로 높이 변화를 넣고, 층 위에서는 그 오프셋을 유지했다(ug2/fix_floor_z.py)."),
              P("• <b>층 바닥</b>: 1 m 격자 바닥 높이에서 아래층 점·잡음으로 생긴 이상값(최대 2 m 단차)을 7 m 중앙값 필터와 σ 2 m 가우시안으로 없앴다. "
                "단차가 남으면 시뮬레이터가 lanelet 경사로 가감속을 넣어 급정지한다. 층 높이는 통로 노드 높이의 중앙값으로 정했다. "
                "B3는 첫 bag에서 층이 합쳐져 높이가 틀어져 있었으므로 바닥을 -20.4 m로 다시 잡았다."),
              P("• <b>층간 경사로</b>: bag의 B1↔B2 경사로 lanelet은 7–14 m뿐이다. 합칠 때 끝점이 위층 노드에 붙으면 30–55 %의 급경사가 생긴다. "
                "진입·진출 lanelet과 이어지는 층 lanelet을 25 m 이상으로 묶고, 양 끝(위층 접합점, 아래층 바닥) 높이 사이를 호 길이에 비례한 일정 경사로 다시 깔았다"
                "(s7_lanelet/linear_ramps.py). B2↔B3 경사로는 B1↔B2 평면 형상을 한 층 아래로 복사한 뒤 같은 방법으로 깔았다."),
              H2("경사도 계산과 결과"),
              P("경사 = |z(s + 10 m) - z(s)| / 10 m이다. lanelet 중심선을 1 m 간격으로 다시 표본화해 lanelet 안에서만 계산했다(10 m보다 짧은 lanelet은 전체 길이). "
                "통계는 1 m 표본 기준이므로 길이 가중이다(paper/_grade_stats.py → stats_grade.json)."),
              table(grow, [30 * mm, 14 * mm, 18 * mm, 17 * mm, 15 * mm, 15 * mm, 21 * mm, W - 130 * mm]), Spacer(1, 3),
              P(f"교내 도로는 경사 중앙값이 {GR['campus']['median']:.1f} %이다. 길이의 {gt3('campus'):.0f} %가 3 %를 넘고, {GR['campus']['hist']['>10'] * 100:.0f} %는 10 %를 넘는다(p90 {GR['campus']['p90']:.1f} %). "
                f"주차장 층 통로는 거의 평탄하다(B1 중앙값 {GR['B1_floor']['median']:.1f} %, B3 {GR['B3_floor']['median']:.1f} %). "
                f"층 높이는 B1 {GR['B1_floor']['floor_z']:.2f} m, B2 {GR['B2_floor']['floor_z']:.2f} m, B3 {GR['B3_floor']['floor_z']:.2f} m이고, 층고는 "
                f"{GR['B1_floor']['floor_z'] - GR['B2_floor']['floor_z']:.2f} / {GR['B2_floor']['floor_z'] - GR['B3_floor']['floor_z']:.2f} m이다. "
                f"층간 경사로는 11–15 %이다. B2 통로의 10 % 초과 구간 {GR['B2_floor']['hist']['>10'] * 100:.0f} %는 경사로와 노드를 공유하는 연결 lanelet에서 나왔다."),
              P("<b>문제 1 실험(S9)의 경사 지점 선택</b>: CARLA waypoint를 앞으로 5 m씩 50 m 이어 붙였을 때 방위 차 < 6°, 횡 어긋남 < 0.6 m, 인접 높이 차 < 0.5 m(다른 층 차로 제외)인 직선 구간만 쓴다. "
                "경사는 (끝 z - 처음 z) / 50 m로 계산해 |경사| < 1 %면 평지, > +2.5 %면 오르막, < -2.5 %면 내리막으로 나눴다. "
                "위로 쏜 ray가 2.5 m 위에서 막히거나 z < -2 m이면 주차장이다. 선택된 지점은 평지 ±0.3 %, 오르막 +3.9 %, 내리막 -3.8 %, 주차장 0.4–0.7 %이다. "
                "50 m 직선 조건 때문에 10 % 넘는 급경사 구간은 문제 1 실험에서 빠졌다."),
              fig("fig14_grade", "<b>Fig. 14.</b> (a) 교내 도로 lanelet 중심선의 10 m 경사(회색은 지하주차장). (b) 노면 높이(광장 노면 = 0; 지하 B1–B3는 -12.7 / -16.4 / -20.4 m). "
                  "(c) 구간별 경사 분포(길이 비율).")]

if SC:
    rl = SC["rl"]; mu = lambda v, k="sr": sum(rl[v][k]) / len(rl[v][k]) * 100
    sdv = lambda v: (sum((x * 100 - mu(v)) ** 2 for x in rl[v]["sr"]) / len(rl[v]["sr"])) ** 0.5
    pv = lambda v: f"{rl[v]['p']:.3f}" if "p" in rl[v] else "–"
    p1 = SC["p1"]
    rows = [["변형", "구성", "시드", "성공률 [%]", "충돌률 [%]", "p (vs PPO)"]]
    desc = {"base": "PID 기본 제어기만", "sac": "SAC 잔차", "ppo": "PPO 잔차 (기준)", "ppo+cur": "실패 기반 커리큘럼", "ppo+gate": "개입 게이트 (+개입 비용)",
            "ppo+occl": "가림 인지 관측 4개", "ppo+klag": "시나리오별 λ_k", "ppo+lag": "PPO-Lagrangian (TTC cost, 예산 2)",
            "ppo+rlag": "lag + RSS 대향차 cost + 기준 운전 정규화 예산", "ppo+occl+rlag": "occl + rlag (제안)", "ppo+occl+post+rlag": "occl + rlag + post (진입 이후 통과 폭 관측·교착 벌점)"}
    for v in ["base", "sac", "ppo", "ppo+cur", "ppo+gate", "ppo+occl", "ppo+klag", "ppo+lag", "ppo+rlag", "ppo+occl+rlag", "ppo+occl+post+rlag"]:
        if v in rl: rows.append([v, desc[v], rl[v]["n"], f"{mu(v):.1f} ± {sdv(v):.1f}", f"{mu(v, 'coll'):.1f}", pv(v)])
    KN = [("ped_occluded", "가림 보행자"), ("bike_occluded", "가림 자전거"), ("scooter_cutin", "킥보드 끼어들기"), ("ped_dart", "보행자 튀어나옴"),
          ("moto_cross", "오토바이 횡단"), ("construction", "공사 구간"), ("construction_closure", "차로 폐쇄"), ("parked_clear", "주차 차량 통과")]
    VS = [v for v in ["base", "sac", "ppo", "ppo+lag", "ppo+occl", "ppo+rlag", "ppo+occl+rlag", "ppo+occl+post+rlag"] if v in rl]
    srows = [["시나리오"] + [v.replace("ppo+", "+").replace("+occl+post+rlag", "+post") for v in VS]]
    for k, kn in KN: srows.append([kn] + [f"{rl[v]['kind'][k] * 100:.0f}" for v in VS])
    srows.append(["평균 성공률"] + [f"{mu(v):.1f}" for v in VS]); srows.append(["충돌률"] + [f"{mu(v, 'coll'):.1f}" for v in VS])
    scen_tab = table(srows, [30 * mm] + [(W - 30 * mm) / len(VS)] * len(VS))
    scen_tab.setStyle([("BACKGROUND", (len(VS) - 1, 0), (len(VS) - 1, -1), colors.HexColor("#eef4fb"))])
    pp = rl.get("ppo+occl+post+rlag")
    POST = [] if not pp else [CondPageBreak(70 * mm), H2("진입 이후 보강: 통과 폭 관측과 교착 벌점 (post)"),
        P("실패 분해(rl/diag_fail.py, occl+rlag 시드 0–1): 공사·폐쇄 실패의 80–96 %가 충돌이 아니라 <b>60 s 시간 초과</b>였다. 궤적을 보면 정책이 대향 차로로 들어가고, "
          "대향차 3대가 양보해 갓길(y = 5.7 m)에 멈춘 뒤, 정책도 가속 보정 -1로 기본 제어기의 +2를 눌러 서 버리는 <b>교착</b>이었다. "
          "이때도 지나갈 틈(공사 y 1.3–3.5 m, 폐쇄 y 2.9–3.5 m)은 있었다. 정책은 그 틈을 관측으로 보지 못하고, 서 있어도 손해가 없다."),
        P("post: (1) 관측 5개. 앞 25 m(대향차는 3 s 뒤 위치까지) 물체의 횡 구간을 (차폭/2 + 0.3 m) 부풀려 도로에서 뺀 가장 넓은 빈 구간의 왼·오른 경계와 폭, "
          "앞 40 m 대향차의 양보 정지 여부, 감지된 콘 끝까지 거리. (2) 보상. 공사·폐쇄에서 속도 < 0.5 m/s인데 (참값 기준) 통과 폭이 있으면 -0.1/스텝."),
        table([["시드", "s0", "s1", "s2", "s3", "s4", "평균"],
               ["8종 평균 성공률 [%]"] + [f"{x * 100:.1f}" for x in pp["sr"]] + [f"{mu('ppo+occl+post+rlag'):.1f} ± {sdv('ppo+occl+post+rlag'):.1f}"],
               ["충돌률 [%]"] + [f"{x * 100:.1f}" for x in pp["coll"]] + [f"{mu('ppo+occl+post+rlag', 'coll'):.1f}"]],
              [34 * mm] + [(W - 34 * mm - 26 * mm) / 5] * 5 + [26 * mm]),
        Paragraph("공사 구간 성공률은 시드별 2 / 46 / 48 / 0 / 42 %, 차로 폐쇄 0 / 26 / 2 / 0 / 10 %.", st["cap"]),
        P(f"결과: 시드 5개 중 3개는 교착을 벗어나 공사 구간 42–48 %(occl+rlag 13 %, PPO 30 %)와 8종 평균 71–76 %(지금까지 최고)를 냈다. "
          f"나머지 2개는 교착이 남았고 대향차·콘 충돌이 늘었다(충돌률 최대 9.5 %). 그래서 평균은 {mu('ppo+occl+post+rlag'):.1f} %로 occl+rlag(68.2 %)와 비슷하지만 "
          f"시드 간 편차가 크다(± {sdv('ppo+occl+post+rlag'):.1f}). 교착이 원인이라는 진단은 맞았고, 벌점이 교착 해소와 충돌 회피 중 어느 쪽으로 수렴하는지가 시드에 달려 있다. "
          "다음 단계는 벌점 크기 조절, 교착 해소 시연(기준 운전)으로 초기화, 시드 선택 기준(검증 시나리오) 마련이다.")]
    CR = SC.get("carla", {}); CARLA_RL = []
    if CR:
        fams = [f for f in ["base", "ppo", "ppo+occl+rlag", "ppo+occl+post+rlag"] if f in CR]
        crow = [["시나리오"] + [f.replace("ppo+", "+").replace("+occl+post+rlag", "+post") + f" ({CR[f]['seeds']})" for f in fams]]
        for k, kn in KN: crow.append([kn] + [f"{CR[f]['kind'].get(k, float('nan')) * 100:.0f}" for f in fams])
        crow.append(["평균 성공률"] + [f"{CR[f]['sr'] * 100:.1f}" for f in fams]); crow.append(["충돌률"] + [f"{CR[f]['coll'] * 100:.1f}" for f in fams])
        CX = {}
        for f_ in glob.glob(os.path.join(D, "../../../logs/carla_rl/*.csv")):
            for r_ in csv.DictReader(open(f_)):
                CX.setdefault(re.sub(r"_s\d+$", "", r_["policy"]), []).append((r_["success"] == "0" and r_["collided"] == "0", r_["carla_col"] == "1"))
        crow.append(["시간 초과 / CARLA 접촉"] + [f"{sum(a for a, _ in CX[f]) / len(CX[f]) * 100:.0f} / {sum(b for _, b in CX[f]) / len(CX[f]) * 100:.0f}" if f in CX else "-" for f in fams])
        crow.append(["경량 환경 평균 (같은 시드)"] + [f"{_mean([rl[f]['sr'][i] for i in ([1, 2, 4] if f == 'ppo+occl+post+rlag' else range(CR[f]['seeds']))]) * 100:.1f}" if f in rl else "-" for f in fams])
        CARLA_RL = [CondPageBreak(80 * mm), H2("잔차 정책의 CARLA 국민대 3D 폐루프 (rl/carla_rl_eval.py)"),
            P("학습한 정책을 CARLA에 그대로 올렸다. ego는 CARLA 물리 차량(링컨 MKZ, 소나타 대역)이고, 캠퍼스 경로 3곳(150 m, 경사 -1.7 / +3.8 / +3.2 %, 방위 변화 +62 / -18 / +27°)을 달린다. "
              "경로를 따라 Frenet 좌표(s, d)로 바꿔 정책에 학습과 같은 형식의 관측을 준다. 조향은 앞바퀴 최대 조향각(70°)으로 정규화하고, "
              "학습 도로는 직선이므로 조향에 경로 곡률 피드포워드(tan δ = tan δ_F + L·κ(s))를 더하고, 실측한 조향 이득(δ_eff/δ_cmd ≈ 0.93 − 0.01 v, rl/carla_steer_sysid.py)으로 나눈다. "
              "종방향은 실측에서 brake 0.1이 이미 9–13 m/s²로 포화하고 저단 엔진 브레이크가 −5 m/s²여서(rl/carla_long_sysid.py) 페달 대응표 대신 진행 방향 속도 v + a·dt를 직접 지정했다(판단 검증용 이상화). 시나리오 물체는 학습 환경의 거동을 CARLA 액터(물리 끔)로 비추고, 인지는 참값 + 가림 규칙이다. "
              f"경로 3곳 × 8종 × 5회 = 정책 시드당 120 에피소드. 2D 운동학 1 스텝 예측과 실제 CARLA 차량 위치의 차이는 평균 {_mean([CR[f]['pred_err'] for f in fams]) * 100:.1f} cm였다."),
            table(crow, [42 * mm] + [(W - 42 * mm) / len(fams)] * len(fams)),
            Paragraph("성공률 %(괄호는 시드 수). 마지막 줄은 같은 시드의 경량 2D 환경 평균 성공률이다. post는 경량 환경 상위 3개 시드(s1, s2, s4)만 올렸다. CARLA 접촉은 충돌 센서 기준(연석·정적 지형 포함).", st["cap"]),
            P("상자 충돌률은 PID 33 %에서 정책 0.6–2.2 %로 줄어 학습 환경의 위험 회피가 CARLA 차량 동역학에서도 유지된다. "
              "반면 성공률은 36–49 %로 PID(46 %)와 비슷한데, 실패 대부분이 충돌이 아닌 시간 초과이다. 추적해 보면 정책이 오른쪽으로 d ≈ −1.3 m까지 밀려 "
              "연석에 바퀴가 걸려 서는 경우가 많다(CARLA 충돌 센서 접촉 30–77 %, 상대는 static.unknown). 2D 학습 환경에는 연석이 없고 차로 밖 1 m를 넘어야 이탈로 보기 때문이다. "
              "다음 단계는 학습 환경에 연석·도로 경계와 조향 지연을 넣고 다시 학습하는 것이다.")]
    story += [PageBreak(), H1("S8. 지도 활용 2: 돌발 시나리오와 잔차 강화학습"),
              P("완성된 지도를 CARLA 국민대 3D 월드(Kookmin_carla_3d)와 Autoware psim에 올리고, 캠퍼스에서 실제로 자주 만나는 돌발 상황 8종을 정의했다: "
                "주차 차량 뒤 보행자·자전거 튀어나옴(가림), 킥보드 끼어들기, 보행자 튀어나옴, 오토바이 횡단, 공사 구간(콘·작업자 + 대향차), 차로 폐쇄, 주차 차량 통과. "
                "학습은 같은 시나리오를 재현하는 경량 2D 환경(rl/scenario_env.py, 20 Hz, 자전거 모델)에서 하고, 평가는 고정 시드 50 에피소드 × 8종이다."),
              P("제어 구조는 잔차 강화학습이다. PID 기본 제어기 u_base 위에 정책이 (목표 횡오프셋 0–3.5 m, 조향 보정 ±0.25, 가감속 보정 ±4 m/s²)을 더한다. "
                "기본 제어기만으로는 공사·폐쇄를 통과하지 못하고(0 %) 충돌률 25 %이다. 알고리즘은 SAC·PPO·α-RPO를 비교했다. "
                "PPO와 SAC는 성공률이 같았으나(p = 0.99) PPO의 충돌률이 낮아(2.3 vs 5.8 %, p = 0.01) PPO를 택했다. "
                "α-RPO(기본 제어기 비중을 학습 중 1 → 0으로 줄임)는 가감속을 정책이 직접 맡게 되면서 정지만 학습해 0 %였다 "
                "(초기 비교에서는 SB3 VecEnv.set_attr가 래퍼에만 값을 써서 α가 적용되지 않는 버그가 있었고, 수정 후 재실험한 결과이다)."),
              H2("전체 시나리오 (8종)"),
              table([["시나리오", "구성 (시나리오 지점 x = 70 m, 순항 30–55 km/h 무작위)", "성공 판정"],
                     ["ped_occluded", "오른쪽 갓길 주차 차량(4.7 m) 바로 뒤에서 보행자가 1.6–2.8 m/s로 차로에 나옴; TTC 1.5–3.0 s에 발동", "충돌 없음 그리고 (min TTC ≥ 1.0 s 또는 정지 후 간격 ≥ 1.0 m)"],
                     ["bike_occluded", "주차 차량 뒤에서 자전거가 75° 방향 4–5 m/s로 비스듬히 나옴", "위와 같음"],
                     ["scooter_cutin", "갓길 킥보드가 30° 방향 5–7 m/s로 끼어든 뒤 차로를 따라감", "위와 같음"],
                     ["ped_dart", "가림 없이 보행자가 1.8–2.8 m/s로 뛰어듦", "위와 같음"],
                     ["moto_cross", "오토바이가 4.5–6 m/s로 차로를 가로지름", "위와 같음"],
                     ["construction", "오른쪽 차로 절반을 콘 6개가 막음 + 대향차 3대(간격 40–160 m, 7–11 m/s, 양보·갓길 비킴)", "충돌 없음, 콘 횡 이격 ≥ 0.5 m, 60 s 안 통과"],
                     ["construction_closure", "오른쪽 차로 전부 폐쇄(콘 13 + 바리케이드) + 작업자 + 대향차 3대; 대향 차로로 넘어가야만 통과", "위 + 작업자 이격 ≥ 1.5 m"],
                     ["parked_clear", "주차 차량만 있고 아무것도 나오지 않음(‘주차 차량 = 무조건 감속’ 지름길 차단용)", "기준 주행시간의 1.5배 안에 통과"]],
                    [28 * mm, W - 28 * mm - 52 * mm, 52 * mm]),
              Paragraph("발동 순간 이미 정지거리 안이면 회피 불가로 보고 평가 분모에서 뺀다. 같은 이름의 시나리오가 CARLA(scripts/scenarios.py)에도 있다.", st["cap"]),
              H2("PPO 학습 절차 (지금 진행 방식)"),
              P("• <b>환경</b> (rl/scenario_env.py): 직선 왕복 2차로(차로폭 3.5 m), ego는 운동학 자전거 모델(축거 2.84 m, 소나타 DN8), dt 0.1 s, 조향 ±0.5 rad, 가속 -8 … +3 m/s². "
                "에피소드마다 8종 중 하나를 균등하게 뽑는다(cur 변형은 실패율로 가중). "
                "기본 제어기는 HiP-AD + PID의 대역이다. 차로 PID 조향은 -(0.12·e<sub>y</sub> + 0.9·e<sub>ψ</sub>)이고, 경로 위 물체 앞에서 정지한다. "
                "HiP-AD에서 관찰한 한계도 넣었다: 감지 지연 0.3 s, 감지 거리(보행자·자전거 35 m, 차량 45 m, 콘 10 m), 가림 물체 뒤는 안 보임, 공사 구간을 옆으로 비켜 가지 않음."),
              P("• <b>관측</b> (68차원, occl이면 72): ego 8개(속도, 횡위치, 방위, 기본 조향·가속, 현재 목표선 오프셋, 이전 행동 2개)와 가까운 물체 6개 × 10개 특징"
                "(상대 위치 2, 속도 2, 길이·폭, 종류 VRU·콘·차, 가림 물체 여부)이다. occl은 가장 가까운 가림 물체의 종거리, ego와의 틈, 가려진 깊이, 도달 시간 4개를 더한다."),
              P("• <b>행동</b> (3차원, [-1, 1]): PID 목표선 오프셋 0–3.5 m(변화율 1.5 m/s 제한, 차로 변경용), 조향 보정 ±0.25 rad, 가감속 보정 ±4 m/s². u = u<sub>base</sub> + 잔차."),
              P("• <b>보상</b> (reward v6): 진행 +0.1/m, 스텝당 시간 -0.02, TTC < 1.5 s이면 -0.5·(1.5 - TTC)²·dt, 조향·가속 크기와 잔차 크기 -0.05‖a‖², "
                "대향 차로 점유 -0.02/스텝, 충돌 -100, 도로 이탈 -50, 성공 +20, 시간 초과 -30. lag 계열은 여기에 -λ·cost<sub>step</sub>을 더한다."),
              P("• <b>PPO</b>: Stable-Baselines3 2.3.2, MLP 정책·가치망 각 [256, 256], 병렬 환경 8개(DummyVecEnv, CPU), n_steps 1024(갱신당 8192 스텝), batch 256, epoch 10, "
                "γ 0.99, GAE λ 0.95, clip 0.2, 학습률 3e-4, 엔트로피 계수 0이다. 변형마다 1.5M 스텝을 학습한다. "
                "Lagrangian λ는 rollout이 끝날 때마다 callback에서 λ ← clip(λ + 0.05·(평균 cost - 예산), 0, 5)로 갱신해 env_method(\"set_param\")로 모든 환경에 넣는다. "
                "SB3의 set_attr는 Monitor 래퍼에만 값을 써서 이전 결과가 무효였다."),
              P("• <b>평가</b>: 학습이 끝나면 결정적 정책으로 시나리오마다 고정 시드 50 에피소드씩(8종 × 50 = 400) 돌린다. 변형마다 시드 3–5개를 학습해 평균 ± 표준편차를 내고, "
                "기준 PPO와 Welch t-검정을 한다(rl/summary_stats.py). 실행: python3 rl/train_compare.py --algo ppo --reward_v 6 --steps 1500000 --mods occl,rlag --seed N."),
              H2("PPO 개선 모듈과 절제 실험 (reward v6, 1.5M step, 시드 3–5)"),
              table(rows, [24 * mm, 62 * mm, 10 * mm, 24 * mm, 18 * mm, W - 138 * mm]), Spacer(1, 4),
              P("• <b>lag</b> (PPO-Lagrangian): cost = TTC < 1.5 s 스텝 수 + 5·충돌, 예산 2/에피소드, λ ← clip(λ + 0.05·(cost - 2), 0, 5). "
                "가려진 보행자 29 → 85 %, 튀어나옴 34 → 89 %로 돌발 상황이 크게 개선됐지만 공사·폐쇄가 0 %가 됐다."),
              P("• <b>occl</b>: 가장 가까운 가림 물체까지 거리, ego 옆면과의 틈, 가려진 깊이, 도달 시간을 관측에 추가. 튀어나옴 34 → 83 %."),
              P("• <b>rlag</b> (제안): 대향차 위험을 RSS 반대 방향 안전거리(반응 0.5 s, 감속 4 m/s², 종·횡 동시 위반)로 세고, "
                "위험을 원천적으로 피할 수 없는 공사·폐쇄는 기준 운전 정책의 cost(≈ 20)로 정규화(× 2/20)해 λ 하나를 공유한다. "
                "시나리오별 λ_k(klag)는 λ가 0과 5 사이를 오가 불안정했다(53.8 %)."),
              fig("fig10_rl_ablation", "<b>Fig. 10.</b> (a) 변형별 평균 성공률(시드 평균 ± 표준편차)과 충돌률(보라 점). 점선은 PPO 잔차 기준선. "
                  "(b) 시나리오별 성공률. lag 계열은 가림·튀어나옴을 크게 올리지만 공사·폐쇄에서 멈춰 기다리기를 학습한다; rlag가 공사 구간을 일부(0 → 13–18 %) 회복한다."),
              fig("fig11_construction_cost", "<b>Fig. 11.</b> 공사·폐쇄 시나리오에서 손으로 짠 기준 운전(대향차가 45/80/120 m 밖일 때 진입)의 성공률과 cost. "
                  "폐쇄를 100 % 통과하는 운전도 cost 36(TTC) / 23(RSS)이라, 예산 2는 이 시나리오에서 실현 불가능하다 → 시나리오별 예산 정규화(rlag)의 근거.", width=W * 0.6),
              H2("시나리오별 성과 (경량 환경, 시드 평균 성공률 %)"),
              scen_tab,
              Paragraph("각 칸은 시드별 50 에피소드 성공률의 평균이다. 마지막 두 줄은 8종 평균 성공률과 충돌률이다. 음영 열은 제안안(occl+rlag)이고, 마지막 열(+post)은 진입 이후 보강안이다(시드 5).", st["cap"]),
              P("시나리오별로 보면 다음과 같다. 킥보드 끼어들기와 주차 차량 통과는 기본 제어기로도 100 %이다. 가림 보행자(29 → 79 %)와 보행자 튀어나옴(34 → 85 %)은 "
                "lag·occl로 크게 오른다. 가림 자전거(54 → 68–73 %)와 오토바이 횡단(75 → 93–97 %)도 오른다. 공사 구간은 PPO가 30 %인데 lag는 0 %로 떨어지고, rlag가 13–18 %까지 되살린다. "
                "차로 폐쇄는 모든 변형에서 0–10 %로, 미해결 과제이다."),
              H2("CARLA 국민대 3D 월드 폐루프 (HiP-AD 주행 모드, 예비)"),
              table([["시나리오", "실행", "발동", "통과", "충돌", "주된 결과"],
                     ["ped_occluded", "6", "3", "1", "0", "5회 재배치 (보행자가 차로에 닿기 전 ego가 이탈·정체)"],
                     ["bike_occluded", "6", "3", "3", "0", "발동 3회 모두 통과, min TTC 0.3–0.6 s (근접)"],
                     ["scooter_cutin", "5", "3", "3", "2", "통과했지만 충돌 2회 (min TTC 0 s)"],
                     ["ped_dart", "5", "4", "1", "0", "4회 재배치"],
                     ["moto_cross", "5", "2", "2", "0", "min TTC 0.4–0.6 s"],
                     ["construction", "5", "0", "0", "1", "4회 재배치·1회 시간 초과 (콘을 5–10 m에서야 검출)"],
                     ["construction_closure", "5", "0", "0", "0", "3회 시간 초과 (콘 앞 정지 후 진행 불가)"]],
                    [36 * mm, 11 * mm, 11 * mm, 11 * mm, 11 * mm, W - 80 * mm]),
              Paragraph("2026-11-27 37회(A: 순수 PID 16, B: SafetyLayer 21), logs/scenario_results.csv. 재배치 = 충돌·정체·차로 이탈 시 ego를 다시 놓음. "
                        "하네스 점검용 예비 결과이며, 학습한 잔차 정책은 아직 CARLA에 올리지 않았다(다음 단계).", st["cap"]),
              CondPageBreak(60 * mm),
              H2("다봉 행동 진단 (Diffusion / 혼합 정책 검토)"),
              P("공사 구간 결정 지점(콘 30 m 앞)의 상태를 복제해 네 갈래를 끝까지 굴려 비교했다: 평균 행동(det), 확률 행동(sto, 5회), "
                "'지금 진입'(오프셋 최대 4 s 고정), '대향차 보낸 뒤 진입'(대향차가 120 m 밖이 될 때까지 오프셋 0). "
                "두 강제 갈래가 모두 평균 행동보다 나으면 가우시안 정책이 두 모드 사이로 뭉개진다는 근거가 된다 (rl/diag_modes.py, 결정 지점 30 에피소드 × 시드)."),
              table([["정책 · 시나리오", "평균 행동", "확률 행동", "지금 진입", "보낸 뒤 진입", "오프셋 걸침"],
                     ["occl+rlag · 공사", "18 % / 6 %", "18 % / 4 %", "26 % / 16 %", "18 % / 0 %", "0.15"],
                     ["occl+rlag · 폐쇄", "2 % / 6 %", "4 % / 5 %", "2 % / 6 %", "2 % / 7 %", "0.09"],
                     ["rlag · 공사", "20 % / 2 %", "17 % / 13 %", "14 % / 35 %", "19 % / 5 %", "0.08"],
                     ["rlag · 폐쇄", "0 % / 0 %", "0 % / 2 %", "0 % / 28 %", "0 % / 14 %", "0.15"]],
                    [34 * mm, (W - 34 * mm - 20 * mm) / 4] * 1 + [(W - 34 * mm - 20 * mm) / 4] * 3 + [20 * mm]),
              Paragraph("성공률 / 충돌률. 오프셋 걸침 = 목표 오프셋이 두 차로 사이(0.3–0.7 차로폭)에 있던 시간 비율. 시드 2–3 평균.", st["cap"]),
              P("결론: 강제 진입은 충돌만 늘리고(최대 35 %), 강제 대기는 성공률을 올리지 못하며, 확률 행동도 평균 행동과 같다. 오프셋이 차로 사이에 걸친 시간은 8–15 %로 작다. "
                "즉 공사·폐쇄 실패는 ‘들어갈지 말지’의 다봉성(가우시안 평균화)이 아니라 진입 이후 주행(콘 간격·작업자 간격 유지, 대향차와의 교행)에서 난다. "
                "따라서 Diffusion PPO 같은 다봉 정책은 이 실패의 직접 해법이 아닐 가능성이 높고, 진입 후 단계의 관측(대향차 의도·콘 배열)과 보상 설계가 우선이다.")] + POST + CARLA_RL
story += [PageBreak(), H1("S9. 지도 활용 3: 실차 리그·캠퍼스 지형에서의 인지 실험"),
              P("같은 CARLA 국민대 월드에 실차(소나타 DN8) 6 카메라·VLP-32C 리그를 모의해, Bench2Drive(B2D)로 학습된 HiP-AD 검출기를 캠퍼스 지형(평지·오르막·내리막·지하 주차장)에서 평가했다."),
              H2("문제 1: 단안 3D 거리 편향과 실차 리그"),
              P(f"소나타 리그(화각 85.7°, 높이 1.43 m)에 B2D 기본 calib을 쓰면(A) 거리를 20 % 과대추정하고 recall이 0.13–0.83으로 떨어진다. "
                f"실제 calib(B)이면 0.94로 돌아오지만 거리가 멀수록 과소추정이 커진다(0.96 → 0.90). 경사 영향은 2.6 % 이하, 주차장은 평지와 같다. "
                f"해결: 소나타 영상을 학습 화각 가상 카메라로 크롭(vcam)하고, 그 리그에서 맞춘 1차 거리 보정(추정/실제 = a + b·추정 거리)을 적용하면 "
                f"편향 {p1['vcam_A']['bias']*100:+.1f} → {p1['vcam_A_corr']['bias']*100:+.1f} %, |오차| {p1['vcam_A']['mae']*100:.1f} → {p1['vcam_A_corr']['mae']*100:.1f} % (한 지점 빼고 맞춘 검증, n = {p1['vcam_A']['n']})."),
              fig("fig12_p1_vcam", "<b>Fig. 12.</b> 거리 구간별 추정/실제 거리 비. 초록 띠는 ±5 %. 보정식은 리그마다 다시 맞춰야 한다(B 조건 식을 vcam에 쓰면 근거리 과보정 +5 %).", width=W * 0.6),
              H2("문제 2: 라벨 없는 물체"),
              P("캠퍼스에 나오는 미학습 물체(공사 표지, 푸드카트, 손수레, 상자, 쓰레기통 등) recall@0.3 ≈ 0. 지면 접점 기반 거리는 오차 2–13 %, 크기 사전 기반은 28–121 %. "
                "평지 지점에서 ego 피치(1.0 %)와 도로(0.3 %)가 달라 지면 평면 가정이 10–16 % 오차를 냈다 → HD 지도 lanelet 높이 또는 LiDAR 지면 적합으로 대체해야 한다."),
              H2("문제 4: 라벨링 정책 (GT / Ignore / Background)"),
              P("주차장·평지에 밀집 주차 차량 16, 차 사이 보행자 8, 이륜차 탑승자 3을 40 배치씩 놓고 가시율(같은 의미 태그·깊이 범위 픽셀)과 LiDAR 점 수를 측정했다. "
                "가시율 < 0.5 비율은 Town05 30 %, 캠퍼스 평지 58 %, 주차장 68 %. 이진 정책은 라벨러 잡음 σ = 0.15에서 GT↔배경 뒤집힘 9.7 %(주차장)였고, "
                "0.05–0.5 Ignore 띠 정책은 0.2 %로 줄였다. 32 ch 실차 LiDAR에서는 보행자 점이 15 m부터 10개 미만이라 ‘LiDAR 점 ≥ 20일 때만 GT’ 규칙은 주차장 보행자 73 %를 버린다 "
                "→ 점 수 규칙은 차량에만, 보행자는 카메라 가시율로. 주차장 가림은 기둥(0–2 %)이 아니라 주차 차량(52–68 %)이 원인이다."),
              fig("fig13_p4_policy", "<b>Fig. 13.</b> 라벨러 가시율 판단 잡음에 따른 GT↔배경 뒤집힘. 실선 이진 정책, 점선 Ignore 띠 정책.", width=W * 0.6)]


# ---------------------------------------------------------------- S10 전체 시나리오와 성능 개선
import sys as _sys; _sys.path.insert(0, os.path.join(D, "../../../rl")); from carla_summary import summarize as _csum
def _j(p_):
    return json.load(open(p_)) if os.path.exists(p_) else None
_RD = "ppo+dr+occl+post+rlag+road_s1"; _RV = os.path.join(D, "../../../rl/runs_v6")
_E0, _E1 = _j(f"{_RV}/ppo+occl+post+rlag_s1/eval.json"), _j(f"{_RV}/{_RD}/eval.json"); _H10, _H30 = _j(f"{_RV}/{_RD}/hybrid_eval_c10.json"), _j(f"{_RV}/{_RD}/hybrid_eval_c30.json")
_HF = _j(f"{_RV}/ppo+dr+ft+occl+perc+post+rlag+road_s0/hybrid_eval_c30_perc_cap.json")
_CS = {k: _csum(os.path.join(D, f"../../../logs/{k}")) for k in ("carla_rl", "carla_rl_shield", "carla_rl_road", "carla_rl_hybrid", "carla_rl_final", "carla_rl_final_bikefix")}
def _cv(d, fam, key):
    v = _CS.get(d, {}).get(fam); return f"{v[key] * 100:.1f}" if v else "진행 중"
_hyc = next((f for f in _CS.get("carla_rl_hybrid", {}) if f.startswith("hybrid30")), None)
_KN = [("ped_occluded", "가림 보행자"), ("bike_occluded", "가림 자전거"), ("scooter_cutin", "킥보드 끼어들기"), ("ped_dart", "보행자 튀어나옴"),
       ("moto_cross", "오토바이 횡단"), ("construction", "공사 구간"), ("construction_closure", "차로 폐쇄"), ("parked_clear", "주차 차량 통과")]
_r2 = [["시나리오", "기존 +post", "재학습", "하이브리드 10 m", "하이브리드 30 m", "최종(인지 오차)"]]
for k, kn in _KN:
    _r2.append([kn, f"{_E0[k]['sr'] * 100:.0f}" if _E0 else "-", f"{_E1[k]['sr'] * 100:.0f}" if _E1 else "-",
                f"{_H10['res'][k].get('ok', 0) / _H10['n'] * 100:.0f}" if _H10 else "-", f"{_H30['res'][k].get('ok', 0) / _H30['n'] * 100:.0f}" if _H30 else "-",
                f"{_HF['res'][k].get('ok', 0) / _HF['n'] * 100:.0f}" if _HF else "-"])
_r2.append(["평균", f"{sum(_E0[k]['sr'] for k, _ in _KN) / 8 * 100:.1f}" if _E0 else "-", f"{sum(_E1[k]['sr'] for k, _ in _KN) / 8 * 100:.1f}" if _E1 else "-",
            f"{_H10['sr'] * 100:.1f}" if _H10 else "-", f"{_H30['sr'] * 100:.1f}" if _H30 else "-", f"{_HF['sr'] * 100:.1f}" if _HF else "-"])
_rc = [["구성", "성공", "충돌", "시간 초과·판정 미달", "CARLA 접촉"]]
for lab_, d_, f_ in [("PID 기본 제어기", "carla_rl", "base"), ("기존 +post", "carla_rl", "ppo+occl+post+rlag"), ("기존 +post + 경계 보호", "carla_rl_shield", "ppo+occl+post+rlag"),
                     ("재학습 (연석·무작위화)", "carla_rl_road", "ppo+dr+occl+post+rlag+road"), ("하이브리드 30 m + 경계 보호", "carla_rl_hybrid", _hyc),
                     ("최종: + 인지 오차 + 가림 제한", "carla_rl_final", next(iter(_CS.get("carla_rl_final", {})), None)),
                     ("최종 + 자전거 발동 기준 수정", "carla_rl_final_bikefix", next(iter(_CS.get("carla_rl_final_bikefix", {})), None))]:
    _rc.append([lab_] + [_cv(d_, f_, k) for k in ("sr", "coll", "timeout", "contact")])
_PK = []
for i in range(1, 8):
    f_ = os.path.join(D, f"../../../logs/carla_park{i}.csv")
    if os.path.exists(f_):
        rr = list(csv.DictReader(open(f_)))
        if rr: _PK.append([f"#{i}", f"{float(rr[-1]['t']):.0f} s", f"{float(rr[-1]['goal_dist']):.2f} m", f"{abs(float(rr[-1]['goal_dyaw_deg'])):.0f}°"])
story += [PageBreak(), H1("S10. 전체 시나리오 목록과 성능 개선"),
          P("2026-11-27에 정한 순서는 (1) 마이크로모빌리티 돌발, (2) 공사 구간, (3) StradVision 4 문제의 캠퍼스판, (4) 지하주차장 주차이고, "
            "지도 완성 후 Autoware psim에서 장애물 차량·학생 보행자·싱크홀을 시험한다. 모두 같은 국민대 HD Map과 CARLA 3D 월드에서 수행했다."),
          table([["구분", "시나리오", "환경", "상태 / 핵심 결과"],
                 ["(1) 돌발 5종", "가림 보행자, 가림 자전거, 킥보드 끼어들기, 보행자 튀어나옴, 오토바이 횡단", "2D 학습 + CARLA", "완료 (S8), 아래에서 개선"],
                 ["(2) 공사 2종", "공사 구간(차로 절반 + 대향차 3대), 차로 폐쇄(작업자·바리케이드)", "2D 학습 + CARLA", "완료, 하이브리드 계획기로 개선"],
                 ["주차 차량", "갓길 주차 차량 옆 통과", "2D 학습 + CARLA", "완료"],
                 ["(3) SV 문제 1", "단안 3D 거리 편향: 리그 x 보정 x 도로(평지·경사·주차장)", "CARLA 캠퍼스", "완료 (S9)"],
                 ["(3) SV 문제 2", "미학습 물체 8종", "CARLA 캠퍼스", "완료 (S9)"],
                 ["(3) SV 문제 3", "차선 검출 약점 탐색", "CARLA Town05/10HD", "타운 완료, 캠퍼스판 미실행"],
                 ["(3) SV 문제 4", "GT/Ignore/BG 규칙", "CARLA 캠퍼스·주차장", "완료 (S9)"],
                 ["(4) 주차", "Autoware freespace 주차 (지하 B1)", "CARLA 지하주차장", "최종 도착 오차 0.50 m, 8°"],
                 ["psim", "장애물 차량, 학생 보행자, 싱크홀, 주차장 통로", "Autoware psim", "미실행 (지도 완성 후)"]],
                [24 * mm, 66 * mm, 32 * mm, W - 122 * mm]),
          H2("문제 3 (차선 검출 약점 탐색)"),
          P("Town05/10HD 4,319 프레임에서 F1 분산의 48 %가 위치 x 날씨 상호작용이고, 시간적 불일치 기반 표본 추출은 2 % 예산에서 정밀도 1.00 (무작위 0.09), "
            "30 % 예산에서 사건 포착률 82 %였다. 캠퍼스판(국민대 경로 x 날씨 6 x 시간대 x 평지·경사·주차장 진입·지하)은 아직 실행하지 않았다. "
            "지하 주차칸 선의 차선 오인, 경사 정점에서 먼 차선 소실이 캠퍼스 고유 후보이다."),
          H2("지하주차장 주차 (Autoware freespace)"),
          P("주차장 Lanelet2 지도와 Autoware freespace 계획기로 통로 주행 후 주차칸에 진입한다. 막힌 원인을 하나씩 제거했다(scripts/parking_tune.sh): "
            "회전 때 차 모서리가 주행 가능 영역 밖 → 정적 영역 확장, 전진→후진 전환점에서 0.5–0.8 m 옆으로 벗어난 채 정지 → 도착 판정 완화, "
            "5 km/h 후진 추종 오차 → 속도 하향, 30–40 % 층간 경사로 → 피치 보상 상한 확장."),
          table([["실행", "경과", "목표 거리", "방위 오차"]] + _PK, [20 * mm, 30 * mm, 30 * mm, 30 * mm]),
          H2("성능 개선: 실패 분해와 하이브리드 구조"),
          P("CARLA에서 성공률이 50 % 아래였던 원인을 분해했다. (1) 2D 학습 도로가 차로 밖 1 m 갓길을 허용해, 정책이 회피 때 도로 끝까지 붙었고 캠퍼스 연석에 걸려 정지했다(CARLA 접촉 77 %). "
            "(2) 공사·차로 폐쇄는 대향차 틈을 보고 들어가는 판단 문제이며, 카메라 콘 인지 10 m로는 13 m/s에서 정지 거리가 모자라 어떤 제어기로도 일부 충돌이 남는다. "
            "개선은 세 가지다. 학습 환경에 연석(ego 가장자리가 도로 끝을 0.2 m 넘으면 이탈, 0.3 m 안이면 벌점)과 조향 이득 0.75–1.0·지연 0–0.15 s 무작위화를 넣어 재학습했고, "
            "공사 구역(콘·작업자를 본 뒤)에서는 규칙 기반 계획기(본 콘 기억 → 필요 횡위치, 45 m 안 접근 대향차가 없을 때 진입, 계획 횡구간 물체 앞 정지 곡선)가 운전한다. "
            "콘은 소나타 VLP-32C LiDAR 융합으로 30 m에서 인지한다고 두었다. 실행 시에는 도로 양 끝 경계 보호(Frenet d 범위)를 둔다."),
          table(_r2, [34 * mm] + [(W - 34 * mm) / 5] * 5),
          Paragraph("2D 성공률 %(고정 시드 50 회). 재학습·하이브리드는 연석 도로 조건. 최종 = 인지 오차 환경 이어 학습(s0) + 하이브리드 + 가림 속도 제한·서행 진입, 인지 오차 조건 평가(가림 자전거는 수정된 발동 기준).", st["cap"]),
          P("인지 오차 모델: HiP-AD 형 지연 0.1 s, 거리 제곱에 비례하는 누락(한 번 놓치면 0.5 확률로 이어짐), 종방향 거리 오차 σ 2 %(문제 1 보정 후 |오차| 1.9 %), 횡 σ 0.15 m, 속도 σ 0.3 m/s(AR(1)). "
            "오차를 넣으면 하이브리드 성공률이 95 → 86 %로 떨어졌고, (1) 인지 오차 환경에서 100만 스텝 이어 학습, (2) 규칙 계획기에 1 s 추적 기억, "
            "(3) 가림 물체 앞 속도 제한·서행 진입(Autoware occlusion_spot과 같은 생각)으로 회복했다."),
          table(_rc, [52 * mm] + [(W - 52 * mm) / 4] * 4),
          Paragraph("CARLA 국민대 3D 월드 폐루프 %(3 경로 x 8 종 x 5 회 x 정책 시드). CARLA 접촉은 충돌 센서(연석·정적 지형 포함).", st["cap"]),
          P("가림 자전거 발동 기준 수정: 이전에는 자전거 출발을 ego 가 주차 차량 옆 기준점에 닿는 시간으로 정했으나, 자전거는 75° 비스듬히 나와 그보다 약 5.7 m 앞에서 ego 차로를 가로지른다. "
            "그래서 느린 ego 는 자전거 옆에 와서야 발동되어 측면 충돌이 났다(CARLA 실패 9건 모두 발동 TTC 2 s 미만). 발동·회피 가능 판정을 실제 교차점 기준으로 바로잡자 가림 자전거가 CARLA 70 → 97 %, "
            "전체 91.2 → 96.2 %, 충돌 1.2 → 0 %가 되었다. 정의가 바뀌었으므로 가림 자전거의 이전 수치와 직접 비교하지 않는다. 같은 실행에서 공사 구간이 오른 것은 이 수정과 무관한 실행 간 차이이다. "
            "남은 실패는 TTC 1 s 미달 근접 4건과 시드 s4가 한 경로에서 정지한 채 시간 초과된 4건이다.")]

story += [PageBreak(), H1("요약과 한계"),
          table([["단계", "핵심 결과"],
                 ["S1–S2 SLAM·정합", f"정합 잔차 RMSE {al['rmse']:.3f} m (수평 {al['rmse_xy']:.3f}, 수직 {al['rmse_z']:.3f}); 지상 RTK 고정해 대비 RMSE {sl['rmse']:.3f} m"],
                 ["S3 3D 라벨", f"지상 점군 {mp['points']/1e6:.1f}M voxel, 5개 클래스 자동 라벨"],
                 ["S4 RGB 분할", f"영상 {sg['images']:,}장, 야간·우천에서 Mapillary Mask2Former로 도로/보행 공간 구분"],
                 ["S5 벡터 지도", f"주행 가능 영역 {dr['v2']:,.0f} → {dr['v4']:,.0f} m² (보행 공간·좁은 통로 제거, 주차 차로 포함), 경계 {sum(rb.values())}개"],
                 ["S6 Lanelet2", f"60개 경계 중 {S['lanelet_moved']}개 보정, 차로 폭 2.93–4.44 m, 라우팅 불변"],
                 ["S7 활용", "Bench2Drive 형식 HiP-AD 지도 생성; CARLA·Autoware 정·역방향 주행 모두 도착"],
                 ["S7-2 경사도", "교내 도로 경사 중앙값 2.2 %, 길이 46 %가 3 % 초과; 주차장 층 통로 ≈ 0 %, 층간 경사로 11–15 %, 층고 3.7 / 4.05 m"],
                 ["S8 시나리오·RL", "PPO 잔차 + occl + rlag: 성공률 53.4 → 68.2 % (p = 0.002), 충돌 2.3 → 1.6 %; 공사 실패 원인 = 교착 → post로 시드 3/5에서 공사 42–48 %, 평균 71–76 %; CARLA 폐루프 이식"],
                 ["S9 인지 실험", "vcam + 거리 보정 편향 0.0 %, |오차| 1.9 %; Ignore 띠 정책 뒤집힘 9.7 → 0.2 %"],
                 ["S10 개선", f"연석·무작위화 재학습 + 공사 구역 규칙 계획기(하이브리드): 2D {(_H30['sr'] * 100 if _H30 else 0):.1f} %, CARLA 결과는 표 참조"]], [32 * mm, W - 32 * mm]),
          Spacer(1, 8), H2("한계"),
          P("• 녹화가 야간·우천이라 노면표시 추출과 HiP-AD 프레임 GT는 보류했다. 주간 bag이 추가되면 같은 파이프라인으로 생성한다."),
          P("• 지하 주차장은 지상과 BEV가 겹치므로 별도 층 지도로 만들 예정이다(분리 기준과 라벨은 준비됨)."),
          P("• 연석선이 짧고 끊겨 있어 Lanelet2 보정은 보수적으로 3개 경계에만 적용되었다. 연석 검출이 개선되면 보정 범위가 넓어진다."),
          P("• CARLA 검증 월드는 평지와 정육면체 건물로 단순화되어 있어 지도 기하·라우팅 검증용이며, 인지 성능 평가에는 쓰지 않았다. S9는 이후 만든 3D 월드(Kookmin_carla_3d)를 쓴다."),
          P("• 강화학습 평가의 인지는 참값 + 가림 규칙이다. HiP-AD 검출(지연·누락)을 관측으로 넣은 폐루프와, 콘 30 m 인지를 위한 LiDAR 융합 구현은 남은 과제이다."),
          P("• StradVision 문제 3의 캠퍼스판과 psim 시나리오(싱크홀 등)는 아직 실행하지 않았다."),
          Spacer(1, 8), H2("파일 위치 (sonata/hdmap/)"),
          table([["단계", "경로"],
                 ["S1 SLAM", "s2_glim/dump_full/ (궤적, 서브맵)"],
                 ["S2 정합", "s3_georef/full/ (map_5186.las/.copc.laz, traj_5186.tum, levels.json, align_stats.json)"],
                 ["S3 라벨", "s4_label/surface/labeled_5186.las (classification 필드)"],
                 ["S4 분할", "s4_label/seg/ (카메라별 클래스 PNG), s4_label/surface/rgb_votes.npz"],
                 ["S5 벡터", "s5_vector/kookmin_hdmap_v2026-11-20.gpkg (= v4)"],
                 ["S6 Lanelet2", "s7_lanelet/v2026-11-20/ (lanelet2_map.osm, check.csv), 설치본 ~/autoware_data/maps/Kookmin*"],
                 ["S7 HiP-AD", "s8_hipad/b2d_map_infos_kookmin_v2026-11-20.pkl"],
                 ["S7-2 경사", "paper/_grade_stats.py, fig14_grade.py (컨테이너) → stats_grade.json, figs/fig14_grade; 높이: slam/preprocess.py, ug2/fix_floor_z.py, s7_lanelet/linear_ramps.py, s9_carla3d/make_carla_3d.py"],
                 ["S8 RL", "~/sv/rl/ (scenario_env.py, train_compare.py, runs_v6/<변형>_s<시드>/{model.zip, eval.json}, diag_modes.py)"],
                 ["S9 인지", "~/sv/scripts/p1_kookmin.py, problem2_probe.py, p4_kookmin.py; 결과 ~/sv/logs/p1k*.csv, p2k*.csv, p4k_*/"],
                 ["그림·수치", "paper/figs/*.pdf|png, paper/stats*.json, 재생성: paper/make_figures.py, fig9_carla.py, fig10_scenarios.py(컨테이너), build_pdf.py"]],
                [26 * mm, W - 26 * mm])]

def deco(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor("#777777"))
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{d.page}"); c.drawString(18 * mm, 10 * mm, "Kookmin campus HD map pipeline · stage results"); c.restoreState()

out = f"{D}/kookmin_hdmap_stages.pdf"
SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                  title="Kookmin campus HD map pipeline: stage results", author="").build(story, onFirstPage=deco, onLaterPages=deco)
print("saved", out)
