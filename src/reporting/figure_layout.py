import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import style

style.use()
plt.rcParams["savefig.bbox"] = "standard"
BLUE, ORANGE, GREY, DARK = "#2B6CB0", "#C05621", "#6B6B6B", "#222222"
W, H = 103, 68
fig = plt.figure(figsize=(5.15, 3.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_axis_off()
ax.set_xlim(0, W)
ax.set_ylim(0, H)


def say(x, y, s, size=7.5, color=DARK, ha="center", va="center", **k):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, **k)


def scene(x, top, bottom, name, caption):
    ax.add_patch(Rectangle((x, 41), 22, 20, fc="#F4F4F4", ec="#9A9A9A", lw=0.8))
    for (label, col), y in zip((top, bottom), (52, 42.5)):
        ax.add_patch(Rectangle((x + 4, y), 14, 7.6, fc="white", ec=col, lw=1.4))
        say(x + 11, y + 3.8, label, color=col)
    say(x + 11, 63.8, name, 8)
    say(x + 11, 38, caption, style="italic")


scene(5, ("cat", BLUE), ("chair", ORANGE), "layout $B$", "a cat on a chair")
scene(48, ("chair", ORANGE), ("cat", BLUE), r"reflected layout $\rho_y B$", "a cat under a chair")
ax.add_patch(FancyArrowPatch((29, 50), (46, 50), arrowstyle="-|>", mutation_scale=9, lw=1, color=DARK))
say(37.5, 54.5, "reflect the\nboxes only", 7, linespacing=1.15)
say(75, 60, "cat to chair, vertical", ha="left")
say(90, 54.8, "$B$")
say(98, 54.8, r"$\rho_yB$")
ax.plot([75, 101.5], [52.4, 52.4], color="#BBBBBB", lw=0.6)
say(75, 49.6, "unsigned", 7, GREY, ha="left")
say(90, 49.6, "1.2")
say(98, 49.6, "1.2")
say(75, 45.2, "signed", 7, GREY, ha="left")
say(90, 45.2, "+1.2")
say(98, 45.2, "\u22121.2")


def card(x, y, w, h, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=ec, lw=0.9))


say(5, 31, "one attention head, query = cat", 8, ha="left")
card(4, 9, 15, 14, DARK)
say(11.5, 16, "weights $\\alpha$\nfrom content\nand gate", 7, linespacing=1.2)
card(27, 17.5, 25, 9.5, GREY)
say(39.5, 22.25, "gate only (ORT):\ncontent of the chair", 7, linespacing=1.2)
card(27, 1.5, 25, 13, BLUE)
say(39.5, 11.9, "readout adds:", 7)
say(39.5, 8.6, "where the chair is", 7)
say(39.5, 4.6, r"$\Sigma_j\,\alpha_{ij}\,\phi_{ij}$", 7.5)
for y0, y1 in ((18, 22), (14, 8.5)):
    ax.add_patch(FancyArrowPatch((19.6, y0), (26.4, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=DARK))

say(59, 31, "layout contrast", 8, ha="left")
say(87, 26, "$B$")
say(97, 26, r"$\rho_yB$")
ax.plot([59, 101.5], [23.6, 23.6], color="#BBBBBB", lw=0.6)
for y, s, marks in ((20.4, "a cat above a chair", ("true", "false")), (15.6, "a cat below a chair", ("false", "true"))):
    say(59, y, s, 7, ha="left", style="italic")
    for x, m in zip((87, 97), marks):
        say(x, y, m, color=BLUE if m == "true" else GREY, fontweight="bold" if m == "true" else "normal")
ax.plot([59, 101.5], [12.6, 12.6], color="#BBBBBB", lw=0.6)
say(59, 7.6, "unsigned encoder: one answer for\nboth columns, loss $\\geq 2\\log 2$", 7, ha="left", linespacing=1.25)
for l, x, y in (("a", 1, 63.8), ("b", 1, 31), ("c", 55, 31)):
    say(x, y, l, 9, ha="left", fontweight="bold")
fig.savefig(sys.argv[1])
