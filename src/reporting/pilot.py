import ast
import re
import sys

import numpy as np

import rows as R

BOXES = [f"boxes_{d}_{k}" for k in ("seen", "unseen") for d in ("vertical", "horizontal")]


def first_round(path):
    out = {}
    for line in open(path):
        m = re.search(r"/runs/(pilot_\w+(?:\.\d+)?)_val/result\.json (\{.*?\})(?: (\{.*\}))?\s*$", line)
        if not m:
            continue
        r = out.setdefault(m[1], {"name": m[1]})
        block = ast.literal_eval(m[2])
        if "CIDEr-D" in block:
            r.update(block)
        else:
            r["accuracy"] = {k: v[1] for k, v in block.items()}
            r["flipped"] = {k: v[2] for k, v in block.items()}
    return out


def second_round(path):
    out = {}
    for line in R.read(path):
        head, *blocks = [b.split() for b in line.split(" | ")]
        if not head[0].startswith("p_"):
            continue
        r = {"name": head[0].removesuffix("_val")}
        r.update(zip(R.METRICS, map(R.number, head[1:])))
        r["accuracy"] = dict(zip(R.PROBES, map(R.number, blocks[0])))
        r["flipped"] = dict(zip(R.PROBES, map(R.number, blocks[1])))
        out[r["name"]] = r
    return out


def box(r, key="accuracy"):
    return float(np.mean([r[key][k] for k in BOXES]))


def weights(one, two):
    found = []
    for name, r in one.items():
        m = re.fullmatch(r"pilot_signed_([\d.]+)", name)
        if m:
            found.append((float(m[1]), 1, 1, r))
    for name, r in two.items():
        m = re.fullmatch(r"p_([\d.]+)_from(\d+)", name)
        if m:
            found.append((float(m[1]), int(m[2]), 2, r))
    return sorted(found, key=lambda x: x[:3])


def reinforce(two):
    found = []
    for name, r in two.items():
        m = re.fullmatch(r"p_rl_([\de.-]+)_([\d.]+)", name)
        if m:
            found.append((float(m[1]), float(m[2]), r))
    return sorted(found, key=lambda x: x[:2])


def choose(found, least=80.0):
    good = [x for x in found if x[0] > 0 and box(x[3]) >= least]
    return max(good, key=lambda x: x[3]["CIDEr-D"])


def table(found):
    out = []
    for w, start, n, r in sorted(found, key=lambda x: (x[2], x[0], x[1])):
        out.append(" & ".join([str(n), f"{w:g}", str(start) if w else "--", f"{r['CIDEr-D']:.1f}", f"{r['METEOR']:.1f}",
                               f"{r['accuracy']['human']:.1f}", f"{box(r):.1f}", f"{box(r, 'flipped'):.1f}"]) + r" \\")
    return "\n".join(out)


def pretrained(path):
    out = {}
    for line in open(path):
        m = re.search(r"(microsoft/git\S+|Salesforce/blip\S+) (\w+) (\{.*\})\s*$", line)
        if m:
            out.setdefault(m[1], {})[m[2]] = ast.literal_eval(m[3])
    return out


def direction_rows(path):
    keys = ["human", "boxes_vertical_seen", "boxes_vertical_unseen", "boxes_horizontal_seen", "boxes_horizontal_unseen", "vsr_held_out"]
    names = {"Salesforce/blip-image-captioning-large": r"BLIP-L \citep{li2022blip}", "microsoft/git-large-coco": r"GIT-L \citep{wang2022git}"}
    out = []
    for name, label in names.items():
        r = pretrained(path)[name]
        flips = np.mean([r[k]["flipped"] for k in keys if "flipped" in r[k]])
        out.append(" & ".join([label, *(f"{r[k]['accuracy']:.1f}" for k in keys), f"{flips:.1f}"]) + r" \\")
    return "\n".join(out)


if __name__ == "__main__":
    one = first_round(sys.argv[1])
    two = second_round(sys.argv[2]) if len(sys.argv) > 2 else {}
    found = weights(one, two)
    print(table(found))
    print()
    print(direction_rows(sys.argv[1]))
    if two:
        for lr, k, r in reinforce(two):
            print(f"{lr:g} {k:g} CIDEr-D {r['CIDEr-D']:.2f} METEOR {r['METEOR']:.2f} human {r['accuracy']['human']:.1f} boxes {box(r):.1f} flips {box(r, 'flipped'):.1f}")
        w, start, _, r = choose(found)
        print("chosen", w, "from epoch", start, f"CIDEr-D {r['CIDEr-D']:.2f}, boxes {box(r):.1f}")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as f:
            f.write(table(found) + "\n")
