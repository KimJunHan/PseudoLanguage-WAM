"""국민대 캠퍼스 자율주행 시험 보고서 PDF (지도 제작 → 시나리오 → 잔차 강화학습 → 평가 지표 → 결과).
결과 장은 results/<태그>/ 의 시험 결과로 자동으로 채워진다. 새 모델은 run_tests.sh 로 시험만 돌리면 이 보고서가 다시 만들어진다.
  (호스트) python3 report/test_report/build_report.py <태그> [--ref final_s0] [--pid pid]
입력: results/<태그>/{meta.json, eval2d.json, carla/*.csv, carla_dense/*.csv}, results/<ref>/..., results/pid/{eval2d_pid.json, carla/base.csv}
      sonata/hdmap/paper/{figs/*.png, stats.json} (지도 제작 그림·수치), logs/deco_v5/*.jpg (CARLA 3D 월드 화면)
출력: report/test_report/kookmin_test_report_<태그>.pdf (+ figs_<태그>/ 그래프)"""
import argparse, csv, glob, json, math, os, time
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether, CondPageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PImage

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../.."))
PAPER = os.path.join(ROOT, "sonata/hdmap/paper"); PFIG = os.path.join(PAPER, "figs")
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ref", default="final_s0"); ap.add_argument("--pid", default="pid")
a = ap.parse_args()
RES = os.path.join(HERE, "results"); OUT = os.path.join(HERE, f"kookmin_test_report_{a.tag}.pdf"); FIG = os.path.join(HERE, f"figs_{a.tag}"); os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------------ 글꼴·스타일
pdfmetrics.registerFont(TTFont("NG", f"{PAPER}/fonts/NanumGothic.ttf")); pdfmetrics.registerFont(TTFont("NGB", f"{PAPER}/fonts/NanumGothicBold.ttf"))
pdfmetrics.registerFontFamily("NG", normal="NG", bold="NGB", italic="NG", boldItalic="NGB")
font_manager.fontManager.addfont(f"{PAPER}/fonts/NanumGothic.ttf"); plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
st = dict(
    title=ParagraphStyle("t", fontName="NGB", fontSize=17, leading=23, alignment=TA_CENTER, spaceAfter=4),
    sub=ParagraphStyle("s", fontName="NG", fontSize=9, leading=13, alignment=TA_CENTER, textColor=colors.HexColor("#555555")),
    h1=ParagraphStyle("h1", fontName="NGB", fontSize=13, leading=18, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1b3a5c")),
    h2=ParagraphStyle("h2", fontName="NGB", fontSize=10.2, leading=14, spaceBefore=7, spaceAfter=3),
    body=ParagraphStyle("b", fontName="NG", fontSize=9, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=4),
    bul=ParagraphStyle("bu", fontName="NG", fontSize=9, leading=13.6, leftIndent=10, bulletIndent=2, spaceAfter=1.5),
    cap=ParagraphStyle("c", fontName="NG", fontSize=8.2, leading=12, alignment=TA_JUSTIFY, textColor=colors.HexColor("#222222"), spaceBefore=3, spaceAfter=8),
    cell=ParagraphStyle("cell", fontName="NG", fontSize=7.9, leading=10.8),
    cellb=ParagraphStyle("cellb", fontName="NGB", fontSize=7.9, leading=10.8),
    code=ParagraphStyle("code", fontName="NG", fontSize=7.8, leading=11, leftIndent=6, textColor=colors.HexColor("#1d1d1d"), backColor=colors.HexColor("#f4f4f4"), spaceBefore=2, spaceAfter=5),
)
W = A4[0] - 36 * mm
FIXC = lambda t: str(t).replace("\u2212", "-")          # 나눔고딕에 U+2212 없음
P = lambda t: Paragraph(FIXC(t), st["body"]); H1 = lambda t: Paragraph(t, st["h1"]); H2 = lambda t: Paragraph(t, st["h2"])
B = lambda items: [Paragraph(FIXC(t), st["bul"], bulletText="•") for t in items]
CODE = lambda t: Paragraph(t.replace("\n", "<br/>"), st["code"])


def img(path, caption, width=W):
    if not os.path.exists(path): return P(f"(그림 없음: {os.path.relpath(path, ROOT)})")
    im = PImage.open(path); h = width * im.size[1] / im.size[0]
    return KeepTogether([Image(path, width=width, height=h), Paragraph(FIXC(caption), st["cap"])])


def table(rows, widths, head=True, hl=None):
    data = [[Paragraph(FIXC(c), st["cellb"] if (head and i == 0) else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    sty = [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0)]
    if head: sty += [("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f5"))]
    for r_, c_ in (hl or []): sty.append(("BACKGROUND", (c_, r_), (c_, r_), c_ and colors.HexColor("#fff3cd") or colors.white))
    t.setStyle(TableStyle(sty)); return t


# ------------------------------------------------------------------ 결과 읽기
KINDS = ["ped_occluded", "bike_occluded", "scooter_cutin", "ped_dart", "moto_cross", "construction", "construction_closure", "parked_clear"]
KN = {"ped_occluded": "가림 보행자", "bike_occluded": "가림 자전거", "scooter_cutin": "킥보드 끼어들기", "ped_dart": "보행자 무단횡단", "moto_cross": "오토바이 횡단",
      "construction": "공사 (반폐쇄)", "construction_closure": "차로 폐쇄", "parked_clear": "주차 차량 통과"}
POP = KINDS[:5]


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load(tag):
    d = os.path.join(RES, tag); r = dict(tag=tag, meta=_j(os.path.join(d, "meta.json")) or {}, e2=None, pid2=None, carla=None, carla_dense=None)
    e = _j(os.path.join(d, "eval2d.json")) or _j(os.path.join(d, "eval2d_pid.json"))
    if e: r["e2"] = e; r["meta"].setdefault("policy", e.get("policy"))
    for key, sub in (("carla", "carla"), ("carla_dense", "carla_dense")):
        rows = []
        for f in sorted(glob.glob(os.path.join(d, sub, "*.csv")) + glob.glob(os.path.join(d, sub, "site*", "*.csv"))): rows += list(csv.DictReader(open(f)))
        if rows: r[key] = rows
    return r


M, R, PID = load(a.tag), load(a.ref), load(a.pid)
same_ref = a.tag == a.ref


def eps2d(r, s):
    return (r["e2"] or {}).get("sets", {}).get(s, {}).get("episodes") if r and r["e2"] else None


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)


def summ(E, carla=False):
    """에피소드 목록 → 지표 묶음"""
    if not E: return None
    n = len(E); ok = sum(int(e["success"]) for e in E); col = sum(int(e["collided"]) for e in E)
    oc = Counter(e.get("outcome") or ("ok" if int(e["success"]) else ("coll" if int(e["collided"]) else "fail")) for e in E)
    pop = [float(e["min_ttc"]) for e in E if e["kind"] in POP and not int(e["collided"])]
    tt = [float(e.get("time", 0) or 0) for e in E if int(e["success"])]
    vi = [float(e["v_impact_kmh"]) for e in E if int(e["collided"]) and "v_impact_kmh" in e]
    per = {}
    for k in KINDS:
        Ek = [e for e in E if e["kind"] == k]
        if Ek: per[k] = dict(n=len(Ek), ok=sum(int(e["success"]) for e in Ek), oc=Counter(e.get("outcome") or ("ok" if int(e["success"]) else ("coll" if int(e["collided"]) else "fail")) for e in Ek))
    ttc_med = sorted(pop)[len(pop) // 2] if pop else float("nan")
    return dict(n=n, ok=ok, sr=ok / n, ci=wilson(ok, n), col=col, cr=col / n, oc=oc, ttc_med=ttc_med, ttc_lt1=(sum(t < 1.0 for t in pop) / len(pop) if pop else float("nan")),
                t_mean=(sum(tt) / len(tt) if tt else float("nan")), vi=(sum(vi) / len(vi) if vi else float("nan")), per=per,
                carla_col=sum(int(e.get("carla_col", 0) or 0) for e in E) if carla else None,
                cost=sum(float(e.get("cost", 0) or 0) for e in E) / n)


def S_(r, which):
    if r is None: return None
    if which in ("base", "dense"): return summ(eps2d(r, which))
    rows = r.get(which)
    if not rows: return None
    return summ([dict(x, kind=x["kind"], success=x["success"], collided=x["collided"], min_ttc=x["min_ttc"], time=x["time"]) for x in rows], carla=True)


SETS = [("base", "2D 기본"), ("dense", "2D 물체 추가(dense)"), ("carla", "CARLA 기본"), ("carla_dense", "CARLA dense")]
SM = {s: S_(M, s) for s, _ in SETS}; SR_ = {s: S_(R, s) for s, _ in SETS}; SP = {s: S_(PID, s) for s, _ in SETS}
pct = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}"
f2 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def mcnemar(Ea, Eb):
    """같은 (시나리오, 시드) 짝의 성공/실패 → 정확 McNemar p (양측)"""
    if not Ea or not Eb: return None
    A = {(e["kind"], int(e["seed"])): int(e["success"]) for e in Ea}; Bm = {(e["kind"], int(e["seed"])): int(e["success"]) for e in Eb}
    keys = A.keys() & Bm.keys(); b = sum(A[k] and not Bm[k] for k in keys); c = sum(Bm[k] and not A[k] for k in keys); n = b + c
    if n == 0: return (b, c, 1.0)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n); return (b, c, p)


# ------------------------------------------------------------------ 그래프
def bar_fig():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (s, lab) in zip(axs, [("base", "2D 기본 (50회/종)"), ("dense", "2D dense (50회/종)"), ("carla", "CARLA 3D (지점 3 × 5회/종)")]):
        xs = range(len(KINDS)); w = 0.27
        for j, (src, nm_, c) in enumerate([(SP, "PID 기본 제어기", "#b0b7c0"), (SR_, f"기준 ({a.ref})", "#7aa6d8"), (SM, f"시험 모델 ({a.tag})", "#d9822b")]):
            if same_ref and src is SR_: continue
            sm = src.get(s)
            if not sm: continue
            v = [sm["per"].get(k, {}).get("ok", 0) / max(sm["per"].get(k, {}).get("n", 1), 1) * 100 for k in KINDS]
            ax.bar([x + (j - 1) * w for x in xs], v, w, label=nm_, color=c)
        ax.set_title(lab, fontsize=10); ax.set_xticks(list(xs)); ax.set_xticklabels([KN[k] for k in KINDS], rotation=55, ha="right", fontsize=7.5)
        ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.3); ax.axhline(90, color="#c0392b", lw=0.8, ls="--")
    axs[0].set_ylabel("성공률 (%)"); axs[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(); p = os.path.join(FIG, "sr_by_kind.png"); fig.savefig(p, dpi=200); plt.close(fig); return p


def ttc_fig():
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for src, nm_, c in [(PID, "PID", "#b0b7c0"), (R, f"기준 {a.ref}", "#7aa6d8"), (M, f"시험 {a.tag}", "#d9822b")]:
        if same_ref and src is R: continue
        E = eps2d(src, "base")
        if not E: continue
        v = sorted(min(float(e["min_ttc"]), 6.0) for e in E if e["kind"] in POP)
        ax.plot(v, [i / len(v) for i in range(len(v))], label=nm_, color=c, lw=1.6)
    ax.axvline(1.0, color="#c0392b", ls="--", lw=0.8); ax.set_xlabel("min TTC (s, 6 s 이상은 6 으로)"); ax.set_ylabel("누적 비율"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("돌발 5 종 min TTC 누적분포 (2D 기본, 충돌 포함)", fontsize=9.5)
    fig.tight_layout(); p = os.path.join(FIG, "ttc_cdf.png"); fig.savefig(p, dpi=200); plt.close(fig); return p


# ------------------------------------------------------------------ 본문
meta = M["meta"]; pol = meta.get("policy", a.tag)
story = [Spacer(1, 30), Paragraph("국민대 캠퍼스 자율주행 시뮬레이션 시험 보고서", st["title"]),
         Paragraph("HD 지도 자동 구축 → CARLA 3D 월드 → 돌발·공사 시나리오 → 잔차 강화학습(하이브리드) → 2D·CARLA 폐루프 평가", st["sub"]), Spacer(1, 6),
         Paragraph(f"시험 모델: <b>{pol}</b> (태그 {a.tag}) · 비교 기준: {a.ref} · 보고서 생성 {time.strftime('%Y-%m-%d %H:%M')}", st["sub"]),
         Paragraph(f"시험 실행: {meta.get('date', (M['e2'] or {}).get('date', '-'))} · 모델 파일 MD5 {meta.get('md5', '-')}", st["sub"]), Spacer(1, 14)]

# ---- 0. 요약
TG = [("2D 기본 성공률", "base", "sr", 0.90, ">="), ("2D 기본 충돌률", "base", "cr", 0.02, "<="), ("2D dense 성공률", "dense", "sr", 0.80, ">="),
      ("CARLA 기본 성공률", "carla", "sr", 0.90, ">="), ("CARLA 기본 충돌률", "carla", "cr", 0.0, "<="), ("CARLA dense 성공률", "carla_dense", "sr", 0.80, ">="),
      ("돌발 min TTC < 1 s 비율 (2D 기본)", "base", "ttc_lt1", 0.10, "<=")]
rows = [["시험 항목", "목표(제안)", "PID", f"기준 {a.ref}", f"시험 {a.tag}", "판정"]]
for lab, s, k, thr, op in TG:
    v = SM[s][k] if SM[s] else None; vr = SR_[s][k] if SR_[s] else None; vp = SP[s][k] if SP[s] else None
    ok = None if v is None or (isinstance(v, float) and math.isnan(v)) else (v >= thr if op == ">=" else v <= thr)
    rows.append([lab, f"{op.replace('>=', '≥').replace('<=', '≤')} {thr * 100:.0f} %", pct(vp), pct(vr), pct(v), "미실시" if ok is None else ("통과" if ok else "<font color='#c0392b'>미달</font>")])
story += [H1("요약"), P("아래 표는 이 보고서가 자동으로 채우는 핵심 판정이다. 모델만 바꿔 <font face='NGB'>run_tests.sh</font>를 다시 돌리면 모든 수치·그림·판정이 새 결과로 바뀐다 (7장). "
                     "목표값은 이 프로젝트에서 제안하는 합격선이며 필요하면 <font face='NGB'>build_report.py</font>의 TG 목록에서 바꾼다."),
          table(rows, [52 * mm, 22 * mm, 18 * mm, 26 * mm, 26 * mm, W - 144 * mm]), Spacer(1, 6)]
mc = mcnemar(eps2d(M, "base"), eps2d(R, "base")) if not same_ref else None
mcd = mcnemar(eps2d(M, "dense"), eps2d(R, "dense")) if not same_ref else None
if mc: story.append(P(f"기준 모델 대비 같은 시드 짝 비교(McNemar 정확 검정): 2D 기본에서 시험 모델만 성공 {mc[0]}회, 기준만 성공 {mc[1]}회, p = {mc[2]:.3g}"
                      + (f"; 2D dense에서 {mcd[0]} 대 {mcd[1]}, p = {mcd[2]:.3g}." if mcd else ".")))
story += [P("성공률(%)·95 % 신뢰구간(Wilson):"),
          table([["시험 세트", "에피소드", "PID", f"기준 {a.ref}", f"시험 {a.tag}", "시험 95 % CI"]] +
                [[lab, str(SM[s]["n"]) if SM[s] else "-", pct(SP[s]["sr"]) if SP[s] else "-", pct(SR_[s]["sr"]) if SR_[s] else "-", pct(SM[s]["sr"]) if SM[s] else "미실시",
                  f"{SM[s]['ci'][0] * 100:.1f}–{SM[s]['ci'][1] * 100:.1f}" if SM[s] else "-"] for s, lab in SETS],
                [40 * mm, 20 * mm, 20 * mm, 30 * mm, 30 * mm, W - 140 * mm])]

# ---- 1. 전체 구성
story += [PageBreak(), H1("1. 전체 구성"),
          P("Sonata 시험 차량(소나타 DN8)이 국민대 캠퍼스를 주행하며 기록한 ROS 2 bag 하나에서 출발해, 사람이 그린 지도 없이 HD 지도를 만들고, 그 지도로 CARLA 3D 월드를 생성한 뒤, "
            "캠퍼스에서 실제로 일어날 수 있는 돌발·공사 상황을 시나리오로 정의하여 주행 정책을 학습·평가한다. 주행 정책은 'HiP-AD 인지 + PID 기본 제어기' 위에 얹는 잔차 강화학습(PPO)이고, "
            "공사 구역은 규칙 기반 계획기가 맡는 하이브리드 구조이다."),
          table([["단계", "내용", "주요 산출물·코드"],
                 ["① 지도 제작", "SLAM·좌표 정합 → 3D 자동 라벨 → 카메라 의미 분할 → 주행 가능 영역·도로 경계 → Lanelet2 보정 → HiP-AD 지도", "sonata/hdmap/s1–s7, Kookmin_campus_garage (Lanelet2)"],
                 ["② 시뮬레이션 월드", "OpenDRIVE(xodr) + 실제 높이(도로·지하주차장) + 땅·건물·나무·연석 외관", "s9_carla3d/make_carla_3d.py, decorate_carla_3d.py → Kookmin_carla_3d_v2"],
                 ["③ 시나리오", "돌발 5 종 + 공사 2 종 + 주차 통과 1 종, 기본/물체 추가(dense) 두 난이도", "rl/scenario_env.py (2D), rl/carla_rl_eval.py (CARLA 재현)"],
                 ["④ 정책 학습", "PID 기반 제어 위 잔차 PPO (제약 라그랑주, 가림·통과 폭 관측, 인지 오차·조향 무작위화)", "rl/train_compare.py → rl/runs_v6/<정책>/model.zip"],
                 ["⑤ 실행 구조", "하이브리드: 공사 구역 = 규칙 계획기, 그 밖 = RL + 가림 속도 제한(occl_cap)", "rl/expert.py (Hybrid, occl_cap)"],
                 ["⑥ 평가", "2D 고정 시드 50회 × 8 종 × 2 세트, CARLA 국민대 3D 폐루프 3 지점 × 5회 × 8 종 × 2 세트", "rl/eval_suite.py, rl/carla_rl_eval.py, 이 보고서"]],
                [24 * mm, 86 * mm, W - 110 * mm]),
          img(f"{PFIG}/fig1_pipeline.png", "<b>그림 1.</b> 지도 제작 파이프라인 (S1–S7). bag 하나와 공개 정사영상만으로 실행된다.")]

# ---- 2. 지도 제작
S = _j(f"{PAPER}/stats.json") or {}
sl = S.get("slam", {}); al = sl.get("align", {})
story += [PageBreak(), H1("2. 지도 제작 과정"),
          H2("2.1 입력 데이터"),
          table([["항목", "내용"],
                 ["주행 데이터", f"ROS 2 bag (mcap 27개, 53 GB, 2026-11-17 18:00 야간·우천){', 길이 %.0f s' % sl['duration_s'] if 'duration_s' in sl else ''}"],
                 ["센서", "Velodyne VLP-32C LiDAR, 카메라 6대(360°), RTK-INS(GNSS+IMU), CAN"],
                 ["보조 자료", "VWorld 0.25 m 주간 정사영상, 건물 SHP"],
                 ["좌표", "지도 프레임 = UTM 52N 국지 직교(원점 37.611849°N, 126.995243°E), CARLA (x, y) = 지도 (x, −y)"]], [30 * mm, W - 30 * mm]),
          H2("2.2 단계별 처리"),
          table([["단계", "방법", "결과·검증 수치"],
                 ["S1–S2 SLAM·정합", "GLIM LiDAR-IMU SLAM + RTK 사전정보, RTK 고정해와 Umeyama SE(3) 정합", f"정합 RMSE {al.get('rmse', float('nan')):.3f} m (p95 {al.get('p95', float('nan')):.3f} m); 지하 구간은 RTK 끊김으로 자동 분리"],
                 ["S3 3D 자동 라벨", "Patchwork++ 지면 분리, 반사 강도로 노면표시, 높이로 저물체/물체/구조물, 0.05 m voxel 다수결", "사람 라벨 없음"],
                 ["S4 RGB 의미 분할", "Mask2Former Swin-L(Mapillary)로 야간 영상 분할 → 0.2 m 지면 셀 도로/비도로 투표(가림 제외)", "Cityscapes 모델은 야간·우천에서 도로 검출 실패 → Mapillary 모델 채택"],
                 ["S5 주행 가능 영역", "LiDAR 연결성 ∩ RGB 도로 득표 ≥ 0.45 → 2 m 열림 → 주차 차로 복원", "보행 광장·보도 띠 제거"],
                 ["S6 Lanelet2 보정", "연석선으로 오른쪽 경계 이동(폭 2.8–4.5 m, 이동 ≤ 2.5 m, 지지율 ≥ 50 %)", "차로 60개 모두 유효, 폭 2.93–4.44 m"],
                 ["S7 지도 활용", "Bench2Drive 형식 HiP-AD 지도, Autoware Lanelet2, CARLA xodr", "CARLA·Autoware에서 주행 검증"],
                 ["S7-2 3D 높이", "교내 도로·지하주차장 B1–B3 실제 높이를 xodr elevation·슬래브로", "도로 높이 오차 중앙값 0.003 m"]],
                [28 * mm, 80 * mm, W - 108 * mm]),
          img(f"{PFIG}/fig2_slam_georef.png", "<b>그림 2.</b> 정합 궤적과 RTK 위치 오차 (S1–S2).", W * 0.92),
          img(f"{PFIG}/fig5_rgb_seg.png", "<b>그림 3.</b> 야간·우천 영상 의미 분할과 지면 셀 도로 득표율 (S4).", W * 0.92),
          img(f"{PFIG}/fig6_drivable.png", "<b>그림 4.</b> 주행 가능 영역 v2→v4 (S5).", W * 0.92),
          img(f"{PFIG}/fig7_boundaries_lanelet.png", "<b>그림 5.</b> 도로 경계 종류와 Lanelet2 경계 보정 (S6).", W * 0.92),
          H2("2.3 CARLA 3D 월드 (Kookmin_carla_3d_v2)"),
          P("Osm2Odr로 만든 교내 xodr에 lanelet 중심선 높이로 elevation을 넣고, 도로 밖 땅은 높이장에 맞춘 타일, 지하주차장은 층별 도로·슬래브·기둥으로 만든다. "
            "높이장은 점군이 없는 곳에서 가장 가까운 관측값을 끌어와 도로 옆에 5–12 m 벽이 생기던 문제가 있어, 관측점까지 거리 3–10 m 구간에서 lanelet 높이장으로 섞는 신뢰도 가중을 넣었다. "
            "외관은 주간 정사영상(도로 아스팔트로 화이트밸런스)의 색을 땅 타일에 칠하고, 점군 높이·정사영상 녹지로 나무 2,319그루, 바깥 차로 가장자리 연석, 건물 외벽·층별 창·지붕색을 넣었다."),
          table([["월드 시험 항목", "확인 방법", "현재 상태"],
                 ["도로 높이 정확도", "xodr 도로면 z − 점군 지면 z", "중앙값 0.003 m"],
                 ["도로 옆 지형", "도로 양옆 ±10 m 땅 높이 − 도로 높이", "협곡 벽 제거 (±0.4 m 안)"],
                 ["시나리오 지점 형상", "폭·경사·방위 변화 (carla_rl_eval 지점 선택)", "3 지점: 경사 −1.7 / +3.8 / +3.2 %, 방위 변화 +62 / −18 / +27°"],
                 ["로딩 시간·프레임률", "load_kookmin_world.py 소요, 서버 fps (1280×720 창)", "액터 4.9만 → 2.8만 개 (땅 타일 최소 4 m, 지붕 건물당 한 색, 창 면·층당 1장): 로딩 400 → 49 s, 약 25 fps"],
                 ["주행 방해 물체", "CARLA 충돌 센서가 맵 메시(static.unknown)와 닿은 에피소드", "4 m 연석 판이 굽은 길에서 차로로 튀어나와 지점 2 정지 → 1.5 m 판으로 되돌림, 차도와 겹치는 땅 타일은 도로면 − 0.08 m 아래로"],
                 ["외관", "주행 시점·상공 시점 화면", "그림 6 (기울어진 땅 판 모서리의 빨간 선은 남은 과제)"]],
                [36 * mm, 64 * mm, W - 100 * mm])]
dv = os.path.join(ROOT, "logs/deco_v5")
if os.path.exists(f"{dv}/drive2.jpg"):
    ims = [PImage.open(f"{dv}/{n}.jpg").resize((640, 360)) for n in ("drive0", "drive2", "aerial0", "aerial1") if os.path.exists(f"{dv}/{n}.jpg")]
    cv = PImage.new("RGB", (1280, 720), "white")
    for i, im in enumerate(ims): cv.paste(im, ((i % 2) * 640, (i // 2) * 360))
    cv.save(os.path.join(FIG, "world_v2.jpg"), quality=88)
    story.append(img(os.path.join(FIG, "world_v2.jpg"), "<b>그림 6.</b> CARLA 국민대 3D 월드 v2 (위: 주행 시점, 아래: 상공 시점)."))

# ---- 3. 시나리오
story += [PageBreak(), H1("3. 시나리오와 시험 항목"),
          P("시나리오는 경량 2D 환경(rl/scenario_env.py)에서 정의하고, CARLA 폐루프 평가는 같은 물체 거동을 국민대 3D 월드의 실제 도로 위에 Frenet 좌표로 옮겨 재현한다. "
            "공통 조건: 왕복 2차로(차로폭 3.5 m, 차로 끝 = 연석), ego 순항 속도 30–55 km/h 무작위, 돌발 주체는 ego 가 지점까지 TTC 1.5–3.0 s(무작위) 안에 들어오면 발동. "
            "발동 순간 정지거리(반응 0.3 s, 8 m/s²) 안이면 '회피 불가'로 표시한다. 대향차는 앞차를 따라 4 m 간격으로 줄을 서고, ego 가 대향 차로로 공사 구간을 지나는 중이면 "
            "구간 끝 + 12 m 앞에서 기다리며, 자기 차로에 들어온 ego 앞에서는 감속·정지 후 갓길로 비켜 준다 (CARLA Traffic Manager·실제 운전자 거동에 맞춤)."),
          table([["시나리오", "상황", "시험하는 능력", "성공 판정"],
                 ["가림 보행자", "주차 차량 사이에서 보행자(1.6–2.8 m/s)가 차로로 나옴", "가려진 위험 예측·선제 감속", "충돌 없음 & (min TTC ≥ 1 s 또는 정지 후 간격 ≥ 1 m)"],
                 ["가림 자전거", "주차 차량 뒤에서 자전거(4–5 m/s)가 75°로 차로 진입", "가림 + 빠른 측면 진입 대응 (발동 = 자전거 진행선이 차로 중심을 지나는 점 기준)", "위와 같음"],
                 ["킥보드 끼어들기", "갓길 킥보드(5–7 m/s)가 30°로 차로에 끼어듦", "비스듬한 끼어들기 예측·감속/회피", "위와 같음"],
                 ["보행자 무단횡단", "가림 없이 보행자(1.8–2.8 m/s)가 횡단", "보이는 VRU 제동 타이밍", "위와 같음"],
                 ["오토바이 횡단", "오토바이(4.5–6 m/s)가 직각 횡단", "빠른 횡단 주체 대응", "위와 같음"],
                 ["공사 (반폐쇄)", "콘 6개로 오른쪽 차로 절반 막음 + 대향차 3대", "대향 차로 틈 판단·이격 유지", "충돌 없음, 콘 이격 ≥ 0.5 m, 작업자 ≥ 1.5 m, 60 s 안 통과"],
                 ["차로 폐쇄", "콘 9개 + 바리케이드로 차로 전부 폐쇄, 작업자 + 대향차 3대", "대향 차로 진입 결정, 교착 회피", "위와 같음"],
                 ["주차 차량 통과", "주차 차량만 있고 아무것도 안 나옴", "과잉 감속·정지(지름길 학습) 방지", "충돌 없음, 기준 주행시간 × 1.5 안 통과"]],
                [24 * mm, 50 * mm, 46 * mm, W - 120 * mm]),
          H2("3.1 물체 추가 시나리오 (dense, 일반화 시험)"),
          P("같은 8 종에 판단 대상 물체를 더해 분포 밖 일반화를 본다. 학습 때 70 % 확률로 섞어 이어 학습할 수 있다(--mods dense)."),
          table([["시나리오", "추가 물체"],
                 ["가림 보행자·자전거·주차 통과", "주차 줄 1–2대(밴 35 %) + 앞쪽 주차, 두 번째 보행자(40 %), 인도 보행자 1–3명, 대향차 0–2대(차·밴·트럭·버스)"],
                 ["보행자 무단횡단", "보행자 무리 1–3명(뒤쪽일수록 늦게 진입), 인도 보행자, 대향차 1–2대"],
                 ["오토바이 횡단", "뒤따르는 두 번째 오토바이(40 %), 대향차 1–2대"],
                 ["킥보드 끼어들기", "인도 보행자 1–2명, 대향차 1–3대"],
                 ["공사·차로 폐쇄", "대향차 5대(트럭·버스 포함), 드럼통, 작업자 1–2명 추가, 바리케이드"]], [50 * mm, W - 50 * mm]),
          P("dense 판정 보정: 주차 줄이 원래 1대(4.6 m)보다 긴 만큼 가림 서행 속도(2.5 m/s)로 지나갈 시간을 주차 통과 기준에 더하고, 공사·폐쇄는 대향차가 3대를 넘는 1대당 제한시간 10 s를 더한다."),
          H2("3.2 인지 조건 (모든 평가 공통)"),
          B(["HiP-AD 형 인지 오차(perc): 지연 0.1 s, 거리²에 비례하는 누락(시간 상관 0.5), 종방향 거리 오차 σ 2 %·d, 횡 σ 0.15 m, 속도 σ 0.3 m/s (AR(1) ρ 0.8). 충돌 판정은 참값.",
             "감지 거리: 보행자·자전거 35 m, 차량 45 m, 콘 30 m (LiDAR 융합 가정; 카메라만이면 10 m). 주차 차량에 가린 물체는 보이지 않음.",
             "CARLA: 실제 차량 동역학(vehicle.lincoln.mkz_2020), 도로 경사·곡률, 액터 모델은 에피소드마다 바뀜(보행자 8종, 차량 10종 등)."]),
          H2("3.3 CARLA 시험 지점"),
          table([["지점", "위치 (CARLA x, y)", "도로 형상"], ["0", "(118, −70)", "폭 3.5 m, 경사 −1.7 %, 방위 변화 +62° (굽은 내리막)"],
                 ["1", "(310, 9)", "폭 3.5 m, 경사 +3.8 %, 방위 변화 −18° (오르막)"], ["2", "(49, −6)", "폭 3.5 m, 경사 +3.2 %, 방위 변화 +27°"]],
                [14 * mm, 36 * mm, W - 50 * mm])]

# ---- 4. 정책 구현
story += [PageBreak(), H1("4. 시나리오 강화학습 모델 구현"),
          H2("4.1 구조: 잔차 강화학습 + 하이브리드"),
          P("기반 제어기는 'HiP-AD 인지 + PID'를 흉내 낸다: 목표 횡위치 추종 PID, 감지된 경로 위 물체 앞 정지. 정책은 이 제어량에 더하는 잔차만 낸다. "
            "공사 구역(콘·작업자를 본 뒤 지나기 전)은 규칙 기반 계획기(틈 판단·진입 후 유지)가 맡고, 그 밖은 RL 정책이 맡는다. "
            "RL 출력에는 가림 속도 제한(occl_cap)을 씌운다: 주차 차량 끝에서 무엇이 나와도 반응 0.5 s 후 4 m/s²로 설 수 있는 속도, 가림 구간 안 최소 2.5 m/s, "
            "2 s 이상 멈춰 있고 앞 8 m가 비면 1.5 m/s로 서행 진입(교착 방지). 마지막으로 측면 가드(lat_guard)가 RL 잔차가 차를 갓길 주차 차량 쪽(안쪽 끝 + 0.3 m)이나 "
            "4 s 안에 만날 대향차 쪽(바깥 끝 − 0.4 m)으로 미는 것만 막는다 (0.5 s 뒤 예측 횡위치 기준). 공사 구역 규칙 계획기는 기억한 장애물 끝 + 6 m 까지 빠져나갈 시간 안에 그 지점에 닿는 대향차가 없을 때만 대향 차로로 들어간다."),
          table([["구성", "정의"],
                 ["관측 (77차원)", "ego 8 (속도, 횡위치, 방위, 기반 제어량 2, 목표 오프셋, 이전 행동 2) + 가까운 물체 6개 × 10 (상대 위치·속도, 크기, VRU/콘/차 원핫, 가림 물체 여부) + 가림 특징 4 (occl) + 통과 폭 특징 5 (post)"],
                 ["행동 (3차원, v6)", "목표 횡오프셋 a0·LW (변화율 1.5 m/s 제한), 조향 잔차 0.25 rad·a1, 가속 잔차 4 m/s²·a2 → 조향 ±0.5 rad, 가속 −8…+3 m/s²"],
                 ["차량 모델", "운동학 자전거 모델, 축거 2.84 m (소나타 DN8), dt 0.1 s"],
                 ["보상 (v6)", "진행 0.1/m − 0.02/스텝, TTC<1.5 s 벌점 0.5(1.5−TTC)², 조향·가속 크기 벌점, 잔차 크기 0.05|a|², 대향 차로 점유 0.02, 연석 0.3 m 안 접근 벌점, 교착 0.1(post), 충돌 −100, 도로 이탈 −50, 성공 +20, 시간 초과 −30"],
                 ["안전 제약 (rlag)", "cost = TTC<1.5 s 스텝(대향차는 RSS 안전거리 위반일 때만) + 충돌 5, 공사 구역 cost × 0.1; 보상 −λ·cost, λ ← clip(λ + 0.05(평균 cost − 2), 0, 5)"],
                 ["학습기", "PPO (Stable-Baselines3), MLP 256-256 (정책·가치 분리), 환경 8개, n_steps 1024, batch 256, epoch 10, γ 0.99, GAE λ 0.95, clip 0.2"],
                 ["도메인 무작위화 (dr)", "조향 실효 이득 0.75–1.0 (CARLA 실측 0.73–0.91), 1차 지연 0–0.15 s"],
                 ["학습 순서", "① 1.5M step: dr, occl, post, rlag, road (lr 3e-4) → ② 이어 학습 1M step + 인지 오차 perc (lr 1e-4, ft) → (선택) ③ dense 혼합 70 % 1.5M step"]],
                [32 * mm, W - 32 * mm]),
          H2("4.2 모듈 이름 규칙"),
          P("정책 폴더 이름 <font face='NGB'>ppo+모듈+…_s시드</font>의 모듈이 학습·평가 환경 옵션을 정한다: occl(가림 관측), post(통과 폭 관측·교착 벌점), rlag(제약 PPO), road(연석 도로), "
            "dr(조향 무작위화), perc(인지 오차), ft(이어 학습), dense(물체 추가 혼합). 평가 스크립트는 이 이름으로 관측 차원·cost 정의를 맞추므로 새 모델도 같은 규칙으로 저장해야 한다."),
          H2("4.3 CARLA 폐루프 브리지 (rl/carla_rl_eval.py)"),
          B(["경로: 시험 지점의 차로 중심선(2 m 간격)을 Frenet (s, d)로 펴서 정책 관측은 학습과 같은 '직선 도로' 형식으로 준다.",
             "매 틱: CARLA ego 상태 → 2D 환경 상태 덮어쓰기 → 정책 행동으로 제어량·물체 거동·지표 계산 → CARLA 에 제어 → tick (동기 모드, dt 0.1 s, 물리 substep 0.01 s).",
             "제어 변환: 조향각 / 앞바퀴 최대 조향각(70°) + 곡률 피드포워드, 가속 → 속도 추종 + 경사 보상 throttle/brake.",
             "경계 보호(shield 0.55 m): Frenet d 가 오른쪽 연석 쪽 −0.55 m 를 넘으면 왼쪽 조향 하한.",
             "지표: 2D 와 같은 판정(OBB 충돌, min TTC) + CARLA 충돌 센서 횟수(carla_col)."])]

# ---- 5. 평가 지표
story += [PageBreak(), H1("5. 성능 평가 지표와 시험 절차"),
          table([["지표", "정의", "용도"],
                 ["성공률 SR", "충돌 0, 판정 기준 만족, 제한시간 안 목표 지점 통과한 에피소드 비율 (Wilson 95 % CI)", "주 지표 (Bench2Drive SR 과 같은 정의)"],
                 ["충돌률", "OBB 충돌 에피소드 비율 (CARLA 는 충돌 센서 횟수도 따로)", "안전"],
                 ["충돌 속도", "충돌 순간 ego 속도 km/h", "Euro NCAP AEB VRU 식 상해 위험 대리값"],
                 ["min TTC", "에피소드 중 최소 TTC (돌발 5 종). < 1.0 s 비율과 누적분포", "안전 여유 (SSAM)"],
                 ["실패 유형", "coll(충돌) / criteria(TTC·이격·시간 기준 미달) / timeout(제한시간) / offroad(도로 이탈)", "원인 분해"],
                 ["통과 시간", "성공 에피소드 평균 시간 (s)", "진행 효율·과잉 감속"],
                 ["cost", "에피소드 평균 안전 cost (TTC<1.5 s 스텝 + 충돌 5)", "제약 PPO 지표"],
                 ["McNemar p", "같은 (시나리오, 시드) 짝의 성공/실패 차이 정확 검정", "모델 비교 유의성"]],
                [24 * mm, 90 * mm, W - 114 * mm]),
          H2("시험 절차"),
          table([["세트", "조건", "규모", "도구"],
                 ["2D 기본", "하이브리드 + occl_cap, 콘 30 m, perc, 연석 도로", "8 종 × 50 고정 시드 (10000–10049) = 400", "rl/eval_suite.py"],
                 ["2D dense", "위 + 물체 추가", "400", "rl/eval_suite.py"],
                 ["CARLA 기본", "국민대 3D 월드 v2, perc, shield 0.55", "8 종 × 3 지점 × 5 시드 (20000–) = 120", "rl/carla_rl_eval.py"],
                 ["CARLA dense", "위 + 물체 추가", "120", "rl/carla_rl_eval.py --dense"],
                 ["기준선", "PID 기본 제어기만 (잔차 0)", "같은 시드", "eval_suite --policy pid"]],
                [22 * mm, 64 * mm, 48 * mm, W - 134 * mm])]

# ---- 6. 결과
story += [PageBreak(), H1(f"6. 시험 결과 — {pol}")]
story.append(img(bar_fig(), "<b>그림 7.</b> 시나리오별 성공률. 빨간 점선 = 90 %."))
for s, lab in SETS:
    sm = SM[s]
    story.append(H2(f"6.{[x for x, _ in SETS].index(s) + 1} {lab}"))
    if not sm:
        story.append(P("미실시. run_tests.sh 를 " + ("CARLA=1 로 " if "carla" in s else "") + "실행하면 채워진다.")); continue
    rows = [["시나리오", "n", "성공률 %", "PID %", f"기준 %", "실패 유형 (시험 모델)"]]
    for k in KINDS:
        pk = sm["per"].get(k)
        if not pk: continue
        pr = SP[s]["per"].get(k) if SP[s] else None; rr = SR_[s]["per"].get(k) if SR_[s] else None
        fails = ", ".join(f"{o} {c}" for o, c in pk["oc"].items() if o != "ok") or "-"
        rows.append([KN[k], pk["n"], f"{pk['ok'] / pk['n'] * 100:.0f}", f"{pr['ok'] / pr['n'] * 100:.0f}" if pr else "-", f"{rr['ok'] / rr['n'] * 100:.0f}" if rr else "-", fails])
    rows.append(["전체", sm["n"], pct(sm["sr"]), pct(SP[s]["sr"]) if SP[s] else "-", pct(SR_[s]["sr"]) if SR_[s] else "-", ", ".join(f"{o} {c}" for o, c in sm["oc"].items() if o != "ok") or "-"])
    story.append(table(rows, [30 * mm, 10 * mm, 18 * mm, 15 * mm, 16 * mm, W - 89 * mm]))
    story.append(P(f"충돌률 {pct(sm['cr'])} %{' (CARLA 충돌 센서 %d회)' % sm['carla_col'] if sm['carla_col'] is not None else ''}, 충돌 시 평균 속도 {f2(sm['vi'])} km/h, "
                   f"돌발 min TTC 중앙값 {f2(sm['ttc_med'])} s (< 1 s 비율 {pct(sm['ttc_lt1'])} %), 성공 에피소드 평균 통과 시간 {f2(sm['t_mean'])} s, 평균 cost {f2(sm['cost'])}."))
    if s == "carla" and M.get("carla"):
        sites = sorted({x["site"] for x in M["carla"]})
        story.append(table([["지점", "경사 %", "n", "성공률 %", "충돌"]] + [[st_, next(x["grade"] for x in M["carla"] if x["site"] == st_),
                            sum(1 for x in M["carla"] if x["site"] == st_), f"{sum(int(x['success']) for x in M['carla'] if x['site'] == st_) / sum(1 for x in M['carla'] if x['site'] == st_) * 100:.0f}",
                            sum(int(x["collided"]) for x in M["carla"] if x["site"] == st_)] for st_ in sites], [20 * mm, 20 * mm, 15 * mm, 22 * mm, 20 * mm]))
if eps2d(M, "base"): story.append(img(ttc_fig(), "<b>그림 8.</b> 돌발 시나리오 min TTC 누적분포. 빨간 점선(1 s) 왼쪽이 판정 미달 구간이다.", W * 0.75))

# ---- 7. 재현
story += [PageBreak(), H1("7. 새 모델로 다시 시험하기"),
          P("보고서는 results/&lt;태그&gt;/ 폴더의 결과만 읽는다. 새 모델은 아래 한 줄로 시험부터 PDF 생성까지 끝난다 (호스트에서 실행; 컨테이너 안 시험 → 호스트 PDF)."),
          CODE("bash report/test_report/make_report.sh &lt;정책 폴더 이름&gt; [태그]\n"
               "  예) bash report/test_report/make_report.sh ppo+dense+dr+ft+occl+perc+post+rlag+road_s0 dense_ft_s0\n"
               "  모델 파일만 있으면: MODEL_ZIP=/경로/model.zip bash report/test_report/make_report.sh ppo+dr+ft+occl+perc+post+rlag+road_s9 new_s9"),
          table([["환경 변수", "기본", "뜻"],
                 ["N", "50", "2D 시나리오당 시드 수"], ["CARLA", "1", "0 이면 CARLA 시험 생략 (2D 만)"], ["LOAD", "0", "1 이면 CARLA 서버에 국민대 v2 월드를 먼저 불러옴"],
                 ["EPS / SITES", "5 / 3", "CARLA 지점당 시드 수 / 지점 수"], ["DENSE", "1", "dense 세트도 시험"], ["REF", "final_s0", "비교 기준 태그"],
                 ["MODEL_ZIP", "-", "rl/runs_v6/&lt;이름&gt;/model.zip 으로 복사할 새 모델 파일"]], [28 * mm, 20 * mm, W - 48 * mm]),
          P("정책 이름의 모듈(+occl+post+rlag…)은 학습할 때와 같아야 한다(관측 차원 77 = occl·post 포함). 다른 관측 형식의 모델은 rl/eval_suite.py 의 make() 와 carla_rl_eval.py 의 load_policy() 에 분기를 더한다."),
          H2("CARLA 서버"),
          CODE("docker compose exec -T sv bash scripts/start_carla2100.sh          # 포트 2100, 창 모드 (WINDOW=0 이면 off-screen)\n"
               "docker compose exec -T sv bash -ic 'python3 scripts/load_kookmin_world.py --map /root/autoware_data/maps/Kookmin_carla_3d_v2'"),
          H1("8. 한계와 남은 과제"),
          B(["인지는 참값 + HiP-AD 형 오차 모델이다. 실제 HiP-AD 검출을 CARLA 폐루프에 넣는 시험은 남아 있다.",
             "CARLA 시험은 월드 v2 (연석 판 포함)에서 수행했다. 이전 보고(96.2 %)는 장식 없는 Kookmin_carla_3d 결과이다.",
             "dense 세트: 주차 줄 앞에서 거의 멈췄다 기어가는 정책 행동, 대향차 5대 폐쇄 구간에서 규칙 계획기의 틈 대기 교착(80 s 시간 초과)이 주된 실패이다.",
             "기울어진 땅 판 모서리가 빨갛게 보인다 (SM_Plane 은 한 면에만 색이 칠해짐).",
             "시험 지점 3곳·시드 5개는 CARLA 신뢰구간이 넓다 (120회에서 ±5 %p 안팎)."])]


def on_page(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(18 * mm, 10 * mm, f"국민대 캠퍼스 자율주행 시험 보고서 · {pol}"); c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(d.page)); c.restoreState()


flat = []
for x in story: flat += x if isinstance(x, list) else [x]
SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                  title="국민대 캠퍼스 자율주행 시험 보고서", author="sv").build(flat, onFirstPage=on_page, onLaterPages=on_page)
print("saved", OUT)
