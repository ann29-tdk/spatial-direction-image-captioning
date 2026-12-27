import ast
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import style

PLAIN, WITH = "#8A8A8A", "#0B5FA5"
FIRST, SECOND = "#E69F00", "#56B4E9"
OBJECTS = (("mug", ("mug", "cup"), FIRST), ("table", ("table", "dining table", "coffee table", "desk"), SECOND))
PLACES = ("on", "under", "left", "right")


def examples(log):
    out = {}
    for line in open(log):
        m = re.match(r"CAND 0 \d (.+?) \(\d+, \d+\) (\[[^\]]+\]) (\[.+\])$", line.strip())
        if m:
            place = next(p for p in PLACES if p in m[1].split())
            out[place] = m[1], ast.literal_eval(m[2]), ast.literal_eval(m[3])
    if set(out) != set(PLACES):
        raise ValueError(f"{log}: found {sorted(out)}")
    return [out[p] for p in PLACES]


def share(margin):
    return 100 / (1 + np.exp(-np.array(margin)))


def draw(folder, log, width=5.04, height=2.6):
    found = examples(log)
    photos = [plt.imread(os.path.join(folder, f"mug_{p}_table.png")) for p in PLACES]
    fig, axes = plt.subplots(2, 4, figsize=(width, height), layout="constrained",
                             gridspec_kw={"height_ratios": [1.35, 1], "wspace": 0.03, "hspace": 0.05})
    for i, ((text, margins, boxes), photo) in enumerate(zip(found, photos)):
        top, low = axes[:, i]
        h, w = photo.shape[:2]
        top.imshow(photo)
        top.axis("off")
        for name, known, colour in OBJECTS:
            box = next((b for b in boxes if b[0] in known), None)
            if box:
                x1, y1, x2, y2 = box[2:]
                top.add_patch(Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, fill=False, lw=1.3, ec=colour))
        words = text.split()
        cut = 4 if "to" in words else 3
        top.set_title(" ".join(words[:cut]) + "\n" + " ".join(words[cut:]), fontsize=8)
        p = share(margins).reshape(2, 2)
        for y, (true, turned), colour in zip((0, 1), p, (PLAIN, WITH)):
            low.plot([true, turned], [y, y], color=colour, lw=1.4, zorder=2)
            low.plot(true, y, "o", ms=5.6, mfc="white", mec=colour, mew=1.2, zorder=3)
            low.plot(turned, y, "o", ms=2.8, color=colour, zorder=4)
        low.axvline(50, color="black", lw=0.8, ls=(0, (3, 2)), zorder=1)
        low.set_xlim(-9, 109)
        low.set_xticks([0, 50, 100])
        low.set_ylim(1.55, -0.55)
        low.set_yticks([0, 1], ["ORT", "Signed\n+ CLC"] if i == 0 else [])
        for label in low.get_yticklabels()[1:]:
            label.set_fontweight("bold")
        low.tick_params(axis="y", length=0)
        low.grid(axis="x", color="#E3E3E3", lw=0.6)
        low.set_axisbelow(True)
    keys = [Line2D([], [], ls="", marker="o", ms=5.6, mfc="white", mec="#444444", mew=1.2, label="detected boxes"),
            Line2D([], [], ls="", marker="o", ms=2.8, color="#444444", label="reflected boxes")]
    fig.legend(handles=keys, loc="outside lower center", ncols=2, title_fontsize=8,
               title="Probability of the true caption against its reversal (%)")
    return fig


if __name__ == "__main__":
    style.use(9, 8, 7)
    folder, log, target = sys.argv[1:]
    fig = draw(folder, log)
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    fig.savefig(target)
