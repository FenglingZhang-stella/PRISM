"""Visualize predicted expression with optional paired measurements."""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
import numpy as np


COLORS = ["#E8C547", "#E8963E", "#6DB5AB", "#C9A3CB", "#7BA8D4",
          "#9EC97A", "#9EAAC7", "#ADADAD", "#C24B4B"]
RED = "#CA4A4D"
INK = "#22272A"


@plt.rc_context({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7,
    "axes.linewidth": 0.55, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
})
def plot_expression(predicted, resolution, observed=None, pcc=None):
    spread = predicted.std()
    genes = spread[spread > 0].nlargest(len(COLORS)).index
    if genes.empty:
        raise ValueError("No varying predictions to plot.")
    values = predicted[genes]
    scaled = (values - values.min()) / (values.max() - values.min())
    width = 137 if observed is not None else 90
    fig = plt.figure(figsize=(width / 25.4, 54 / 25.4), dpi=300)
    ax = fig.add_axes([17 / width, 0.205, 70 / width, 0.685])
    y = np.arange(len(genes))
    violins = ax.violinplot(
        scaled.to_numpy(), positions=y, orientation="horizontal", widths=0.55,
        points=100, bw_method="scott", showextrema=False,
    )
    boxes = ax.boxplot(
        scaled.to_numpy(), positions=y, orientation="horizontal", widths=0.19,
        patch_artist=True, manage_ticks=False, showcaps=False,
        flierprops=dict(marker=".", markersize=1.3, markeredgewidth=0, markerfacecolor="#999999"),
        medianprops=dict(color="#272727", lw=0.7), whiskerprops=dict(color="#555555", lw=0.45),
    )
    for color, body, box in zip(COLORS, violins["bodies"], boxes["boxes"]):
        body.set(facecolor=to_rgba(color, 0.19), edgecolor=color, alpha=None, lw=0.65)
        box.set(facecolor=to_rgba(color, 0.38), edgecolor=color, lw=0.5)
    ax.set(yticks=y, yticklabels=genes, ylim=(len(genes) - 0.45, -0.55),
           xticks=np.linspace(0, 1, 6), xlim=(-0.015, 1.015),
           xlabel="Normalized predicted expression")
    if observed is None:
        return fig

    fig.text(0.01, 0.92, "A", weight="bold", fontsize=10)
    fig.text(101 / width, 0.92, "B", weight="bold", fontsize=10)
    ax.text(1.095, 1.04, "PCC", transform=ax.transAxes, ha="center")
    for i, value in enumerate(pcc.loc[genes]):
        label = f"{value:.3f}" if np.isfinite(value) else "–"
        ax.text(1.095, i, label, ha="center", va="center", transform=ax.get_yaxis_transform())

    scores = pcc.dropna().to_numpy()
    if not len(scores):
        raise ValueError("No genes with varying observed and predicted expression.")
    ax = fig.add_axes([115 / width, 0.205, 18 / width, 0.685])
    violin = ax.violinplot(scores, positions=[1.089], widths=0.57, side="high",
                           showextrema=False, bw_method=0.30, points=256)
    violin["bodies"][0].set(facecolor=to_rgba(RED, 0.45), edgecolor=RED, alpha=None, lw=0.6)
    box = ax.boxplot(scores, positions=[1], widths=0.115, showfliers=False, patch_artist=True,
                     medianprops=dict(color="#333333", lw=0.65),
                     whiskerprops=dict(lw=0.45), capprops=dict(lw=0.45))
    box["boxes"][0].set(facecolor=to_rgba(RED, 0.5), edgecolor=RED, lw=0.55)
    x = 1 + np.random.default_rng(54).uniform(-0.33, -0.1, len(scores))
    ax.scatter(x, scores, s=1.6, lw=0, color="#51565B", alpha=0.65)
    ax.set(xlim=(0.5, 1.5), ylabel="Gene-wise PCC", xticks=[1], xticklabels=["PRISM"])
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(axis="x", length=0)
    ax.get_xticklabels()[0].set_weight("bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E7E7E7", lw=0.4)
    ax.set_title(f"Mean = {scores.mean():.3f}", fontsize=7, pad=4)
    return fig
