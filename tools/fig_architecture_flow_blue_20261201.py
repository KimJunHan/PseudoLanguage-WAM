# 신규(2026-12-01): 사용자 요청 12-01 — 전체 구조도에 데이터 흐름(추론 = 실선, 학습 전용 = 점선)을 넣은 청색 판.
#   흐름: 카메라 → 교사(오프라인 QA SFT · 은닉 토큰 캐시) / 학생 인코더 → 리프트(앵커 투영) → 융합기(영상 + 교사 토큰) → 디코더 ×6 → 헤드
#         → (확산 계획기: 앵커 오염 → 디코더가 복원 → splat 재채점) → 궤적 · (B2D) PID 제어.
#   적용된 구성만 그린다(본문 최종 = 이전 언어 최종). 관문 대기 경로(T1–T3, MeanFlow, 교사 토큰 재순위)는 그리지 않는다.
#   값 출처: results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/*.py, models/decoder/unified_decoder.py(577-583, 782-830),
#   models/decoder/language_fusion/qwen_token_attn.py, data/nuscenes/laq_cache/*/_meta.json.
# 사용: python tools/fig_architecture_flow_blue_20261201.py → docs/figures/architecture_flow_blue_20261201.{pdf,png}
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = "/home1/irteam/data-vol1/src/HiP-AD/docs/figures/architecture_flow_blue_20261201"
NAVY, BLUE, SKY, LBLUE, PALE, GRAY = "#0B2E59", "#1F5FA8", "#4A90D9", "#DCE8F7", "#EEF4FB", "#6B7280"
TXT = "#1C2733"
plt.rcParams.update({"font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(14.0, 6.4))
ax.set_xlim(0, 140); ax.set_ylim(0, 64); ax.axis("off")


def box(x, y, w, h, title, lines=(), fc=PALE, ec=SKY, lw=1.4, ls="-", tfs=11.5, fs=10.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=tfs, weight="bold", color=NAVY)
    if lines:
        ax.text(x + w / 2, y + h - 4.6, "\n".join(lines), ha="center", va="top", fontsize=fs, color=TXT, linespacing=1.3)


def arrow(p0, p1, c=BLUE, ls="-", lw=1.8, rad=0.0):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, mutation_scale=14,
                                                      shrinkA=1, shrinkB=1, connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------- 교사 줄(오프라인)
ax.text(1, 62.6, "Teacher (offline, frozen at student time)", fontsize=12, weight="bold", color=NAVY)
box(1, 47, 17, 13, "Cameras", ["6 views x 2 frames", "+ prompt, command,", "ego-state line"])
box(22, 46, 38, 14, "Teacher Qwen2-VL-2B (merged)", ["fine-tuned offline: driving QA", "-> geometry QA (LoRA SFT)",
                                                      "constrained greedy answer, 547 tokens",
                                                      "(objects, map, intent, action)"], fc=LBLUE, ec=BLUE)
box(64, 47, 30, 13, "Hidden-token cache", ["layer 18, bf16, 2,369 x 1,536", "7 folders (context ... action)",
                                           "read from disk in train AND test", "(B2D closed loop: teacher server)"],
    fc="#F3F4F6", ec=GRAY, ls="--")
arrow((18.4, 53.5), (21.6, 53.5))
arrow((60.4, 53.5), (63.6, 53.5))

# ---------------------------------------------------------------- 학생 줄
ax.text(15, 42.0, "Student (trained; solid = inference path, dashed = training only)", fontsize=12, weight="bold", color=NAVY)
Y, H = 20, 19
box(1, Y, 17, H, "Cameras", ["6 views", "256 x 704", "+ lidar2img"])
box(21, Y, 19, H, "Encoder", ["ResNet-50 + FPN", "4 scales, 256-d", "", "teacher MLP", "1536->512->256", "+ type emb."])
box(43, Y, 21, H, "Lift (no BEV)", ["k-means anchors", "det 900 | map 100", "plan 48 | ego 1", "keypoints ->", "lidar2img projection",
                                     "temporal bank + ego", "motion compensation"])
box(67, Y, 24, H, "Fuser + Decoder x6", ["deformable aggregation", "(image features)", "gated cross-attn to", "teacher tokens:",
                                          "F' = F + g (.) A, g0 = 0", "gnn / inter_gnn / temp_gnn", "-> refine anchors"], fc=LBLUE, ec=NAVY, lw=2.0)
box(94, Y, 20, H, "Heads", ["det / track (300)", "map 3 cls x 20 pts", "motion 6 x 12", "ego state 10-d",
                             "plan 3 cmd x 16", "x 6 steps"])
box(117, Y, 22, H, "Select + control", ["command -> 16 modes", "splat occupancy", "rescore (eval)", "-> trajectory",
                                         "B2D: PID ->", "steer / throttle"])
for x0, x1 in ((18.4, 20.6), (40.4, 42.6), (64.4, 66.6), (91.4, 93.6), (114.4, 116.6)):
    arrow((x0, Y + H / 2), (x1, Y + H / 2))
# 교사 캐시 → 융합기(추론에도 쓰임 = 실선)
arrow((79, 46.6), (79, 39.4), c=NAVY, lw=2.2)
ax.text(80, 43.0, "K, V = cache tokens", fontsize=10, color=NAVY, va="center")
# 카메라 → 교사(같은 영상)
arrow((9.5, 46.6), (9.5, 39.4), c=GRAY, ls="--", lw=1.4)
ax.text(10.5, 45.2, "same images", fontsize=10, color=GRAY, va="center")

# 확산 계획기(앵커 오염, 복원은 디코더)
box(43, 1, 30, 14, "Truncated diffusion planner", ["noise plan anchors (map-aligned", "selective Gaussian, t = 8 at test)",
                                                    "+ timestep emb. -> denoised", "by the decoder itself"], fc=LBLUE, ec=BLUE)
arrow((58, 15.4), (58, 19.6), c=BLUE)
ax.text(59, 17.4, "noised plan anchors", fontsize=10, color=BLUE, va="center")

# 손실(학습 전용, 점선)
box(94, 1, 45, 14, "Losses (training only)", ["focal / L1: det, map, motion, ego, plan (per layer)",
                                              "+ aux. depth 0.2 | MCMC SFT: plan target x*",
                                              "no loss on teacher outputs (not distillation)"], fc="#FFFFFF", ec=SKY, ls="--")
arrow((104, 19.6), (104, 15.4), c=SKY, ls="--")
box(21, 3, 19, 11, "Depth net", ["sparse LiDAR depth", "(training only)"], fc="#FFFFFF", ec=SKY, ls="--")
arrow((30.5, 19.6), (30.5, 14.4), c=SKY, ls="--")

handles = [Line2D([0], [0], color=BLUE, lw=2, label="inference (and training forward)"),
           Line2D([0], [0], color=SKY, lw=2, ls="--", label="training only (losses, aux. depth)"),
           Line2D([0], [0], color=GRAY, lw=1.6, ls="--", label="offline teacher / cache")]
ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=10.5, frameon=False)

fig.tight_layout()
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)
print("saved", OUT)
