"""Generate engineering iteration telemetry charts comparing Rev 1, Rev 2, and Rev 3."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "renders"
OUT.mkdir(exist_ok=True)

revs = ["rev1", "rev2", "rev3"]
labels = ["Rev 1\n(Baseline)", "Rev 2\n(Bank + Slope)", "Rev 3\n(Final + Split)"]
reports = {r: json.loads((ROOT / r / "out" / "sim_report.json").read_text()) for r in revs}
trajs = {r: json.loads((ROOT / r / "out" / "sim_trajectories.json").read_text()) for r in revs}

plt.rcParams.update({
    "font.family": "Segoe UI",
    "axes.edgecolor": "#cfd6de",
    "axes.linewidth": 0.9,
})

# 1. Elevation (Z) vs Time across Rev 1, Rev 2, Rev 3
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True, dpi=180)
titles = [
    "Rev 1 — 0/6 Finished (0%)\nLane A Derails · Lane B Stalls",
    "Rev 2 — 3/6 Finished (50%)\nLane B Fixed · Lane A Jams in Funnel",
    "Rev 3 (Final) — 6/6 Finished (100%)\nAll Marbles Race Cleanly to Finish",
]
colors_a = ["#d9381e", "#ef6548", "#fc8d59"]
colors_b = ["#1b66e0", "#4292c6", "#6baed6"]

for ax, r, title in zip(axes, revs, titles):
    tr = trajs[r]["frames"]
    ts = np.array([f["t"] for f in tr])
    n_m = len(tr[0]["pos"])
    for i in range(n_m):
        zs = np.array([f["pos"][i][2] for f in tr])
        is_a = (i % 2 == 0)
        col = colors_a[(i // 2) % 3] if is_a else colors_b[(i // 2) % 3]
        lbl = ("Lane A" if is_a else "Lane B") if i < 2 else None
        ax.plot(ts, zs, color=col, lw=2.0 if i < 2 else 1.2, alpha=0.95 if i < 2 else 0.55, label=lbl)

    ax.axhspan(10, 26, color="#d4f4dd", alpha=0.65, label="Finish Zone" if r == "rev1" else None)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Simulation Time (s)", fontsize=9.5)
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 405)
    ax.grid(True, linestyle="--", alpha=0.35)

axes[0].set_ylabel("Marble Elevation Z (mm)", fontsize=10)
axes[0].annotate("Derail @ Z=255 mm\n(0° bank, 3.2 mm lip)", xy=(2.4, 255), xytext=(4.1, 315),
                 arrowprops=dict(arrowstyle="->", color="#b31b1b", lw=1.3),
                 fontsize=8.5, fontweight="bold", color="#b31b1b")
axes[0].annotate("Stall @ Z=201 mm\n(0.8° flat ramp)", xy=(5.5, 201), xytext=(4.4, 115),
                 arrowprops=dict(arrowstyle="->", color="#1246a0", lw=1.3),
                 fontsize=8.5, fontweight="bold", color="#1246a0")

axes[1].annotate("Throat jam @ Z=131 mm\n(11.4 mm Ø < 12 mm ball)", xy=(5.5, 131), xytext=(3.8, 225),
                 arrowprops=dict(arrowstyle="->", color="#b31b1b", lw=1.3),
                 fontsize=8.5, fontweight="bold", color="#b31b1b")

axes[2].annotate("6/6 finish\n4.7–6.8 s", xy=(5.8, 20), xytext=(6.2, 120),
                 arrowprops=dict(arrowstyle="->", color="#117a37", lw=1.3),
                 fontsize=9, fontweight="bold", color="#117a37")

axes[0].legend(loc="upper right", fontsize=8.5, framealpha=0.92)
fig.tight_layout()
fig.savefig(OUT / "telemetry_elevation.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 2. Stacked Outcome Bar Chart
fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=180)
x = np.arange(len(revs))
fin = [reports[r]["n_finished"] for r in revs]
der = [reports[r]["n_derailed"] for r in revs]
jam = [reports[r]["n_stalled_or_jammed"] for r in revs]

ax.bar(x, fin, width=0.52, color="#16a34a", label="Finished (in collector)")
ax.bar(x, jam, bottom=fin, width=0.52, color="#f59e0b", label="Stalled / Funnel Jam")
ax.bar(x, der, bottom=np.array(fin) + np.array(jam), width=0.52, color="#dc2626", label="Derailed (ejected)")

for i, r in enumerate(revs):
    pct = reports[r]["completion_rate_pct"]
    ax.text(i, 6.22, f"{pct:.0f}% ({fin[i]}/6)", ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("Marbles (out of 6)", fontsize=9.5)
ax.set_ylim(0, 7.3)
ax.set_title("Physics Verification Across Design Iterations", fontsize=11, fontweight="bold", pad=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5, frameon=False)
ax.grid(axis="y", linestyle="--", alpha=0.35)
fig.tight_layout()
fig.savefig(OUT / "telemetry_outcomes.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("CHARTS SAVED")
