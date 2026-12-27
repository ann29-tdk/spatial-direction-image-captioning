import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

import rows as R
import style

PLAIN, WITH = "#8A8A8A", "#0B5FA5"
MODELS = (("ort", False), ("signed", False), ("ort", True), ("signed", True))


def panels(noun):
    return (("Captions,\ndirection", lambda r: r["accuracy"]["human"]),
            ("Captions,\nnoun", lambda r: noun[r["name"]]),
            ("Box\nstatements", lambda r: np.mean([R.boxes(r, k) for k in ("seen", "unseen")])),
            ("VSR\nstatements", lambda r: r["accuracy"]["vsr_held_out"]),
            ("CIDEr-D\n", lambda r: r["CIDEr-D"]))


def draw(data, noun, width=5.0, height=2.5):
    parts = panels(noun)
    fig, axes = plt.subplots(1, len(parts), figsize=(width, height), layout="constrained", gridspec_kw={"wspace": 0.04})
    shown = []
    for v, clc in MODELS:
        g = {r["seed"]: {} for r in R.pick(data, tag="f", variant=v, clc=clc, ensemble=False)}
        for r in R.pick(data, tag="f", variant=v, clc=clc, ensemble=False):
            g[r["seed"]][r["rl"]] = r
        both = [s for s in g.values() if len(s) == 2]
        if not both:
            continue
        colour, dash = WITH if clc else PLAIN, "-" if v == "signed" else (0, (3, 2))
        shown.append((v, clc))
        for ax, (_, value) in zip(axes, parts):
            y = np.array([[value(s[False]), value(s[True])] for s in both])
            for line in y:
                ax.plot([0, 1], line, color=colour, lw=0.7, ls=dash, alpha=0.55, zorder=2)
            ax.plot([0, 1], y.mean(0), color=colour, lw=1.7, ls=dash, marker="s" if clc else "o", ms=4.2, mec=colour,
                    mfc=colour if clc else "white", mew=1.0, zorder=3)
    for ax, (name, _) in zip(axes, parts):
        ax.set_title(name)
        ax.set_xlim(-0.3, 1.3)
        ax.set_xticks([0, 1], ["before", "after"])
        ax.grid(axis="y", color="#E3E3E3", lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[:4]:
        ax.set_ylim(42, 102)
        ax.set_yticks([50, 60, 70, 80, 90, 100])
        ax.axhline(50, color="black", lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    for ax in axes[1:4]:
        ax.tick_params(labelleft=False)
    axes[0].text(-0.2, 49, "chance", ha="left", va="top", fontsize=7)
    axes[4].margins(y=0.08)
    axes[4].yaxis.set_major_locator(MultipleLocator(5))
    axes[0].set_ylabel("Accuracy (%)")
    axes[2].set_xlabel("self-critical training")
    names = {"ort": "ORT", "signed": "Signed"}
    keys = [Line2D([], [], color=WITH if c else PLAIN, lw=1.7, ls="-" if v == "signed" else (0, (3, 2)), marker="s" if c else "o", ms=4.2,
                   mfc=WITH if c else "white", mec=WITH if c else PLAIN, label=names[v] + (" + CLC" if c else "")) for v, c in shown]
    legend = fig.legend(handles=keys, loc="outside lower center", ncols=len(keys))
    for (v, c), text in zip(shown, legend.get_texts()):
        text.set_fontweight("bold" if (v, c) == ("signed", True) else "normal")
    return fig


if __name__ == "__main__":
    style.use()
    results, *controls, target = sys.argv[1:]
    fig = draw(R.rows(results), {r["name"]: r["OBJECT"][1] for r in R.written(*controls) if "OBJECT" in r})
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    fig.savefig(target)
