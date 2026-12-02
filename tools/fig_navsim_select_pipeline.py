# 신규(2026-11-24): NAVSIM 추론 시점 선택 단계 그림(PPT·논문용). 수치는 공식 CSV 3시드 평균(docs/paper_update_navsim_20261124.md 표 출처).
"""출력: docs/iv/figures/navsim_select_pipeline.{pdf,png}"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = "docs/iv/figures/navsim_select_pipeline"
# (제목, 설명, navtest EPDMS, navhard EPDMS — 3시드 평균, 색)
STAGES = [
    ("Student planner", "safety-weighted GRPO\n16 candidate trajectories\n+ model top-1", "88.12", "30.25", "#4e79a7"),
    ("Safety filter", "NC/DAC/TTC risk heads\nreplace top-1 if risk ≥ 0.2\nwith a mode ≥ 0.1 safer", "89.03", "31.41", "#f28e2b"),
    ("Comfort consistency", "inside filter-accepted set:\nlowest predicted two-frame\ncomfort failure vs. prev. output", "89.16", "32.61", "#f28e2b"),
    ("Learned switch", "regress EPDMS gain of each\ncandidate over current pick;\nswitch if gain > 0.01 and\nrisk ≤ max(risk, 0.2)", "90.60", "35.35", "#e15759"),
]


def main():
    fig, ax = plt.subplots(figsize=(10.0, 2.6))
    ax.set_xlim(0, 10.2); ax.set_ylim(0, 2.6); ax.axis("off")
    w, h, gap, y0 = 2.2, 1.45, 0.37, 0.75
    for i, (t, d, v, vh, c) in enumerate(STAGES):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c + "22", ec=c, lw=1.6))
        ax.text(x + w / 2, y0 + h - 0.2, t, ha="center", va="top", fontsize=10, weight="bold", color="#222")
        ax.text(x + w / 2, y0 + h - 0.55, d, ha="center", va="top", fontsize=7.6, color="#333", linespacing=1.25)
        ax.text(x + w / 2, y0 - 0.12, f"navtest EPDMS {v}\nnavhard EPDMS {vh}", ha="center", va="top", fontsize=8.6, color=c, weight="bold", linespacing=1.3)
        if i < len(STAGES) - 1:
            ax.annotate("", xy=(x + w + gap - 0.04, y0 + h / 2), xytext=(x + w + 0.04, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4))
    ax.text(5.1, 2.55, "Inference-time selection (CPU, no retraining); all thresholds and selectors fitted on navtrain only, applied once to navtest / navhard",
            ha="center", va="top", fontsize=8.5, color="#555", style="italic")
    fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT + ".png", dpi=220, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main()
