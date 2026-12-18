"""Draw the pacing bar for section 12 of src/MLSD/ml-system-design.md.

Run from the repository root: python scripts/make_ai_sd_pacing_bar.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
NAVY, TEAL, INK, MUTED, SLATE = "#20317F", "#008C99", "#35425F", "#6F81A7", "#4A5C9E"
phases = [("Clarify", 11, NAVY), ("Metrics + scale", 11, NAVY), ("Architecture", 18, NAVY),
          ("Deep dives (2–3)", 30, TEAL), ("Eval + safety", 15, SLATE), ("Scale, rollout", 9, SLATE), ("Close", 6, NAVY)]
H = 0.45
fig, ax = plt.subplots(figsize=(10, 1.5), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(-1.1, 0.7); ax.axis("off")
x = 0
for i, (label, share, c) in enumerate(phases, 1):
    ax.add_patch(FancyBboxPatch((x + 0.25, 0), share - 0.5, H, boxstyle="round,pad=0,rounding_size=0.6", fc=c, ec="white", lw=1.2, mutation_aspect=0.05))
    ax.text(x + share / 2, H / 2, str(i), ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    ax.text(x + share / 2, -0.18, label, ha="center", va="top", color=INK, fontsize=8.5)
    x += share
ax.annotate("", xy=(100, -0.75), xytext=(0, -0.75), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9))
ax.text(0, -0.85, "Interview start", ha="left", va="top", color=MUTED, fontsize=8)
ax.text(100, -0.85, "End", ha="right", va="top", color=MUTED, fontsize=8)
plt.savefig("src/imgs/ai-sd-pacing-bar.png", bbox_inches="tight", facecolor="white")
