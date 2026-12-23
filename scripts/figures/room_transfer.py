"""Scene01 cross-building transfer bar chart."""
from draw import *

labels = ["Frozen", "Local point", "Local paired"]
power = [43.8, 56.1, 61.1]
mvdr = [10.17, 13.97, 15.23]
fail_pct = [451 / 761 * 100, 343 / 761 * 100, 298 / 761 * 100]
colors = ["#9aa0a6", "#4c78a8", "#f58518"]

fig, axes = plt.subplots(1, 3, figsize=(7.15, 1.85), dpi=300)
x = np.arange(3)
for ax, vals, title_txt, ylab in [
    (axes[0], power, "Retained power", "% of optimum"),
    (axes[1], mvdr, "Panel MVDR", "dB"),
    (axes[2], fail_pct, "Loss above 3 dB", "% of links"),
]:
    bars = ax.bar(x, vals, color=colors, width=0.68)
    ax.set_title(title_txt, fontsize=8, pad=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(vals) * 1.22)
    for rect_bar, v in zip(bars, vals):
        txt = f"{v:.1f}%" if title_txt != "Panel MVDR" else f"{v:.2f}"
        ax.text(
            rect_bar.get_x() + rect_bar.get_width() / 2,
            v + max(vals) * 0.025,
            txt,
            ha="center",
            va="bottom",
            fontsize=6,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.3, alpha=0.4)

fig.tight_layout(pad=0.3, w_pad=0.8)
write(fig, "room_transfer")
