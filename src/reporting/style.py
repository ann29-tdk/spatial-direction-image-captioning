import matplotlib.pyplot as plt


def use(base=8, note=7.5, small=7):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": note,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "patch.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
