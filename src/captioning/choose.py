import glob
import os
import re

import numpy as np

from common import load_json, log, save_json

BOXES = [f"boxes_{d}_{k}" for d in ("vertical", "horizontal") for k in ("seen", "unseen")]
FIRST_ROUND = {(0.1, 1): (110.65, 85.525)}


def results(runs):
    return {os.path.basename(os.path.dirname(f))[:-4]: load_json(f) for f in sorted(glob.glob(f"{runs}/p_*_val/result.json"))}


def choose(found, half, least=80.0):
    xe, rl = dict(FIRST_ROUND), {}
    for name, r in found.items():
        cider = r["metrics"]["CIDEr-D"]
        m = re.fullmatch(r"p_([\d.]+)_from(\d+)", name)
        if m and float(m[1]) > 0:
            xe[float(m[1]), int(m[2])] = cider, float(np.mean([r["probe"][k]["accuracy"] for k in BOXES]))
        m = re.fullmatch(r"p_rl_([\de.-]+)_([\d.]+)", name)
        if m:
            rl[float(m[1]), float(m[2])] = cider
    for title, table in ("weight, first epoch: CIDEr-D, box accuracy", xe), ("learning rate, sharpening: CIDEr-D", rl):
        log(title, table)
    weight, first = max((k for k in xe if xe[k][1] >= least), key=lambda k: xe[k][0])
    lr, sharpen = max(rl, key=rl.get) if rl else (2e-5, 1.0)
    return {"weight": weight, "start": 1 if first == 1 else half + 1, "lr": lr, "sharpen": sharpen, "runs": len(found)}


def decide(runs, half):
    choice = choose(results(runs), half)
    save_json(os.path.join(runs, "choice.json"), choice)
    log("settings", choice)
