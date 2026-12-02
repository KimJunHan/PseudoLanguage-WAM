# 신규(2026-12-01): 학위논문 교사 9 단계 흐름도(청색 팔레트) — 사용자 요청 12-01 "이미지 → 비전 인코더 → 언어 디코더 → QA → 은닉 토큰 캐시".
#   값 출처: ckpts/qwen2-vl-2b/config.json, data/nuscenes/laq_cache/*/_meta.json, data/vla_teacher/v2/grammar.txt,
#   tools/vla_teacher/ (SFT·병합). 출력: docs/figures/teacher_pipeline_blue_20261201.{pdf,png}
# 사용: python tools/fig_teacher_pipeline_blue_20261201.py   (hipad_bw env, matplotlib)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = "/home1/irteam/data-vol1/src/HiP-AD/docs/figures/teacher_pipeline_blue_20261201"
NAVY, BLUE, SKY, LBLUE, GRAY = "#0B2E59", "#1F5FA8", "#4A90D9", "#DCE8F7", "#6B7280"

fig, ax = plt.subplots(figsize=(13.0, 4.9))
ax.set_xlim(0, 130); ax.set_ylim(0, 47); ax.axis("off")


def box(x, y, w, h, step, title, lines, ec=BLUE, fc=LBLUE, tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec=ec, fc=fc, lw=1.4))
    ax.text(x + 1.0, y + h - 1.6, f"{step}  {title}" if step else title, fontsize=9.6, weight="bold", color=tc, va="top")
    ax.text(x + 1.0, y + h - 4.6, "\n".join(lines), fontsize=8.4, color="#1F2937", va="top", linespacing=1.35)


def arrow(x0, y0, x1, y1, c=BLUE, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, ls=ls))


# --------------------------------------------------------------- 위: 캐시 생성(추론) 흐름
ax.text(1, 45.6, "Teacher inference and cache (frozen merged teacher, before the student)", fontsize=10, weight="bold", color=NAVY)
Y, H = 26, 17.5
box(1, Y, 20, H, "①", "Input sample", ["12 camera images", "(6 views x prev 0.5 s + current)", "+ text prompt:", "instruction, command,", "ego state line", "(speed, acc., yaw rate)"])
box(24, Y, 21, H, "②③", "Vision encoder (ViT)", ["32 layers, d = 1280, 16 heads", "patch 14 x 14, 2D-RoPE", "2 x 2 patch merge -> MLP", "-> 1536-d visual tokens", "(current 6 views: 1,080 tokens)"])
box(48, Y, 22, H, "②③", "Language decoder", ["Qwen2, 28 layers, d = 1536", "12 query / 2 KV heads (GQA)", "RMSNorm, SwiGLU (8,960)", "M-RoPE (t, h, w) = (16, 24, 24)", "causal self-attention"])
box(73, Y, 23, H, "⑥", "Constrained answer", ["greedy, fixed grammar, 547 tok:", "Objects: 8 slots x 57", "Map: 68", "Intent: 2 + Action: 6", "-> human-readable text (audit)"])
box(99, Y, 30, H, "", "Output before the student", ["layer-18 hidden states, bf16, 1536-d", "context 1,832 | detection 168", "tracking 40 | motion 240 | map 68", "plan 13 | action 8  (= 2,369 tokens)", "one .pt per sample per folder"], ec=NAVY, fc="#EEF3FA")
for x0, x1 in ((21.8, 23.6), (45.8, 47.6), (70.8, 72.6), (96.8, 98.6)):
    arrow(x0, Y + H / 2, x1, Y + H / 2)

# --------------------------------------------------------------- 아래: 학습 흐름
ax.text(1, 22.3, "Teacher training (ours: ①, ⑤–⑨; pre-training ④ is the public Qwen2-VL release)", fontsize=10, weight="bold", color=NAVY)
Y2, H2 = 1, 19
box(1, Y2, 20, H2, "④⑦", "Load pre-trained", ["Qwen2-VL-2B-Instruct", "(public bf16 weights,", " fine-tuned in fp32)", "+ 2,093 new special tokens"], ec=GRAY, fc="#F3F4F6", tc="#374151")
box(24, Y2, 21, H2, "①", "Geometry QA from GT", ["3D boxes, map, ego trajectory", "-> fixed-grammar answer", "train scenes split 2-fold", "A / B: 350 scenes each", "(325 train + 25 held-out)", "val 150 scenes (75 / 75)"])
box(48, Y2, 22, H2, "⑤⑧", "Fine-tuning (per fold)", ["(0) public driving QA", "     LM + merger, ViT frozen", "(i) LoRA SFT r = 16, alpha = 32", "     q,k,v,o,gate,up,down", "     lr 2e-4, 2 epochs"])
box(73, Y2, 23, H2, "⑨", "Objective", ["next-token cross-entropy", "on answer tokens only", "prompt / image tokens masked", "<na> spans excluded"])
box(99, Y2, 30, H2, "⑥", "Merge + evaluate", ["W <- W + (alpha / r) B A (merged teacher)", "held-out scenes: SFT loss 0.481 / 0.494", "cache answers: parse failures 0", "geometry vs GT / LiDAR / radar"], ec=NAVY, fc="#EEF3FA")
for x0, x1 in ((21.8, 23.6), (45.8, 47.6), (70.8, 72.6), (96.8, 98.6)):
    arrow(x0, Y2 + H2 / 2, x1, Y2 + H2 / 2)
arrow(114, Y2 + H2 + 0.6, 114, Y - 0.8, c=NAVY, ls="--")
ax.text(115, 23.0, "fold-out teacher\ngenerates the cache", fontsize=7.6, color=NAVY, va="center")

fig.tight_layout()
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)
print("saved", OUT)
