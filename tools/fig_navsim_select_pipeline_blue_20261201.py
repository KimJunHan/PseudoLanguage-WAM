# 신규(2026-12-01): NAVSIM 추론 시점 선택 그림 — 청색 판 + (4) 에이전트 기하 교체 단계(12-01 사용자 결정으로 최종 적용, '수정' 분류, 언어 몫 +0.04).
#   원본 tools/fig_navsim_select_pipeline.py(11-24, 3 단계)는 그대로 둔다. 수치: docs/thesis_results_tables_20261201.md §2(3시드 평균).
#   출력: docs/figures/navsim_select_pipeline_blue_20261201.{pdf,png}
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = "/home1/irteam/data-vol1/src/HiP-AD/docs/figures/navsim_select_pipeline_blue_20261201"
NAVY, BLUE, SKY, PALE = "#0B2E59", "#1F5FA8", "#4A90D9", "#A9C6EA"
STAGES = [
    ("Student planner", "safety-weighted GRPO\n16 candidate trajectories\n+ model top-1", "88.12", "30.25", PALE, None),
    ("(1) Safety filter", "NC/DAC/TTC risk heads\nreplace top-1 if risk ≥ 0.2\nwith a mode ≥ 0.1 safer", "89.03", "31.41", SKY, None),
    ("(2) Comfort consistency", "inside filter-accepted set:\nlowest predicted two-frame\ncomfort failure vs. prev. output", "89.16", "32.61", SKY, None),
    ("(3) Learned switch", "regress EPDMS gain of each\ncandidate over current pick;\nswitch if gain > 0.01 and\nrisk ≤ max(risk, 0.2)", "90.60", "35.35", BLUE, None),
    ("(4) Agent-geom. switch", "student-predicted agents\n(boxes + 6-mode motion) vs.\neach candidate: 13 clearance /\ncontact features; same rule θ0",
     "91.08", "36.03", NAVY, "FIX: selection-stage fix, not a\nlanguage contribution (teacher-\nanswer feature share +0.04)"),
]


def main():
    fig, ax = plt.subplots(figsize=(12.8, 3.1))
    w, h, gap, y0 = 2.4, 1.5, 0.3, 1.15
    ax.set_xlim(0, 0.1 + 5 * w + 4 * gap + 0.1); ax.set_ylim(-0.05, 2.95); ax.axis("off")
    for i, (t, d, v, vh, c, tag) in enumerate(STAGES):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c + "26", ec=c, lw=1.8,
                                    ls="-"))
        ax.text(x + w / 2, y0 + h - 0.17, t, ha="center", va="top", fontsize=9.2, weight="bold", color=NAVY)
        ax.text(x + w / 2, y0 + h - 0.5, d, ha="center", va="top", fontsize=7.4, color="#222", linespacing=1.25)
        ax.text(x + w / 2, y0 - 0.1, f"navtest EPDMS {v}\nnavhard EPDMS {vh}", ha="center", va="top", fontsize=8.6,
                color=NAVY if i == 4 else BLUE, weight="bold", linespacing=1.3)
        if tag:
            ax.text(x + w / 2, y0 - 0.66, tag, ha="center", va="top", fontsize=7.6, color=NAVY, linespacing=1.15,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=NAVY, lw=1.0))
        if i < len(STAGES) - 1:
            ax.annotate("", xy=(x + w + gap - 0.04, y0 + h / 2), xytext=(x + w + 0.04, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4))
    ax.text(0.1, 2.9, "Inference-time selection (CPU, no retraining); all thresholds and selectors fitted on navtrain only, applied once to navtest / navhard (3-seed mean)",
            ha="left", va="top", fontsize=8.3, color="#444", style="italic")
    fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT + ".png", dpi=220, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main()
