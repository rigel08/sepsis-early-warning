"""README headline figure from saved results (results/shortcuts.json, workflow_stress.json)."""
import json

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from sepsis.config import FIGURES, RESULTS

plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.titleweight": "bold", "axes.titlesize": 10})
INK, MUTED = "#1f1f1f", "#6b6b6b"
V = json.load(open(RESULTS / "shortcuts.json"))["variants"]
S = json.load(open(RESULTS / "workflow_stress.json"))

# emphasis: the two contrasted variants in colour, the other two as grey context
STYLE = {
    "pattern_only": ("(c) measurement pattern only", "#eb6834", 2.4),
    "physiology": ("(b') physiology only", "#2a78d6", 2.4),
    "full": ("(a) full model", "#3d3d3d", 1.4),
    "no_pattern": ("(b) full minus pattern features", "#a3a3a3", 1.4),
}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1, 0.85]})


def spread(ys, gap):
    """Push label y-positions apart (keeping order) so no two are closer than `gap`."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a_, b_ in zip(order, order[1:]):
        if out[b_] - out[a_] < gap:
            out[b_] = out[a_] + gap
    shift = (sum(out) - sum(ys)) / len(ys)  # re-centre the block
    return [y - shift for y in out]


for ax, metric, title in [(axes[0], "auroc", "Hourly AUROC"), (axes[1], "utility", "PhysioNet utility score")]:
    keys = list(STYLE)
    A = [V[f"{k}/test_A"][metric] for k in keys]
    B = [V[f"{k}/external_B"][metric] for k in keys]
    rng_ = max(A + B) - min(A + B)
    la, lb = spread(A, 0.06 * rng_), spread(B, 0.06 * rng_)
    for k, a, b, ya, yb in zip(keys, A, B, la, lb):
        lab, col, lw = STYLE[k]
        ax.plot([0, 1], [a, b], "-o", color=col, lw=lw, ms=6, mec="white", mew=1.2, zorder=3 if lw > 2 else 2)
        ax.text(-0.06, ya, f"{a:.3f}", ha="right", va="center", fontsize=8, color=INK)
        ax.text(1.06, yb, f"{b:.3f}  {lab}", ha="left", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 1], ["Hospital A\n(development)", "Hospital B\n(external)"])
    ax.set_xlim(-0.35, 1.9)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_title(title, loc="left")

ax = axes[2]
rows = {(r["model"], r["condition"], r["test set"]): r for r in S}
k = "false alerts / non-septic pt-day"
for j, (model, lab, col) in enumerate([("full", "(a) full model", "#3d3d3d"),
                                       ("no_pattern", "(b) without pattern features", "#a3a3a3")]):
    vals = []
    for s in ["test_A", "external_B"]:
        o, n = rows[(model, "original", s)][k], rows[(model, "routine daily labs", s)][k]
        vals.append(100 * (n / o - 1))
    xs = [0 + (j - 0.5) * 0.36, 1 + (j - 0.5) * 0.36]
    bars = ax.bar(xs, vals, 0.34, color=col, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.4, f"+{v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xticks([0, 1], ["Hospital A", "Hospital B"])
ax.tick_params(axis="x", length=0)
ax.set_ylabel("change in false alerts\nper non-septic patient-day")
ax.set_title("Add routine daily labs\n(no new physiology)", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_ylim(0, 22)
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
ax.grid(axis="y", color="#e6e6e6", lw=0.6)

fig.suptitle("Is the model predicting sepsis, or predicting worried doctors?", x=0.01, y=0.995, ha="left",
             fontsize=13, fontweight="bold", color=INK)
fig.text(0.01, 0.915, "A model that never sees a single lab or vital value, only when they were measured, "
         "ties a physiology-only model at the development hospital. It loses the most at a new hospital.",
         fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIGURES / "headline_variants.png", bbox_inches="tight")
print("wrote results/figures/headline_variants.png")
