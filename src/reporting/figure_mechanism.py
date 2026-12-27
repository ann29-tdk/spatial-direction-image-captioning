import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import rows as R
import style

ROWS = ["none", "ort", "unsigned", "discrete", "gate", "signed"]
LABELS = [R.NAMES[v] for v in ROWS]
PLAIN, WITH = "#8A8A8A", "#0B5FA5"


def values(r):
    return (np.mean([R.boxes(r, k) for k in ("seen", "unseen")]),
            np.mean([R.boxes(r, k, "flipped") for k in ("seen", "unseen")]), r["CIDEr-D"])


def draw(data, width=5.15, height=2.75):
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=True, layout="constrained", gridspec_kw={"wspace": 0.05})
    spread = [[], [], []]
    for i, v in enumerate(ROWS):
        for clc, colour, up in ((False, PLAIN, -0.17), (True, WITH, 0.17)):
            g = [values(r) for r in R.pick(data, tag="m", variant=v, clc=clc, rl=False, ensemble=False)]
            for k, ax in enumerate(axes):
                x = np.array([q[k] for q in g])
                if not len(x):
                    continue
                spread[k].extend(x)
                y = i + up
                ax.plot(x, y + np.linspace(-0.07, 0.07, len(x)) * (len(x) > 1), ls="", marker="s" if clc else "o", ms=3.6,
                        mfc=colour if clc else "white", mec=colour, mew=0.9, zorder=3)
                if len(x) > 1:
                    ax.plot([x.mean()] * 2, [y - 0.16, y + 0.16], color=colour, lw=1.6, zorder=2, solid_capstyle="butt")
    axes[0].axvline(50, color="black", lw=0.8, ls=(0, (3, 2)), zorder=1)
    axes[0].text(51.5, -0.72, "chance", ha="left", va="top", fontsize=7)
    axes[0].set_xlim(37, 103)
    axes[0].set_xticks([40, 60, 80, 100])
    axes[1].set_xlim(-5, 105)
    axes[1].set_xticks([0, 25, 50, 75, 100])
    low, high = min(spread[2]), max(spread[2])
    pad = 0.12 * max(high - low, 1)
    axes[2].set_xlim(low - pad, high + pad)
    axes[0].set_ylim(len(ROWS) - 0.45, -0.8)
    axes[0].set_yticks(range(len(ROWS)), LABELS)
    axes[0].get_yticklabels()[ROWS.index("signed")].set_fontweight("bold")
    for ax, name in zip(axes, ("Correct box\nstatements (%)", "Choice follows\nthe layout (%)", "CIDEr-D")):
        ax.set_xlabel(name)
        ax.grid(axis="x", color="#E3E3E3", lw=0.6)
        ax.set_axisbelow(True)
        for y in range(1, len(ROWS)):
            ax.axhline(y - 0.5, color="#EFEFEF", lw=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
    keys = [Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=PLAIN, label="without CLC"),
            Line2D([], [], ls="", marker="s", ms=4, color=WITH, label="with CLC"),
            Line2D([], [], color="#555555", lw=1.6, ls="", marker="|", ms=7, mew=1.6, label="mean of the seeds")]
    fig.legend(handles=keys, loc="outside lower center", ncols=3)
    return fig


if __name__ == "__main__":
    style.use()
    source, target = sys.argv[1:]
    fig = draw(R.rows(source))
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    fig.savefig(target)
