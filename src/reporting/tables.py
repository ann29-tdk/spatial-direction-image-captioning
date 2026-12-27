import argparse
import json
import os

import numpy as np

import rows as R

FULL = (("none", False), ("ort", False), ("ort", True), ("signed", False), ("signed", True))


def label(v, clc):
    return ("ORT" if v == "ort" else R.NAMES[v]) + (" + CLC" if clc else "")


def bold(text, what):
    start = {"mechanism": "Signed & ", "captions": "Signed & CLC & "}.get(what, "Signed + CLC")
    lines, clc = text.split("\n"), what != "mechanism"
    for k, line in enumerate(lines):
        clc = clc or "{CLC}" in line
        if clc and line.startswith(start):
            lines[k] = " & ".join(c if c == "--" else rf"\ours{{{c}}}" for c in line[:-3].split(" & ")) + r" \\"
    return "\n".join(lines)


def mechanism(data):
    out = []
    for title, clc, names in (("No contrast", False, R.VARIANTS), ("Reversed captions only", False, ["signed_t"]), ("CLC", True, R.VARIANTS)):
        out += [r"\midrule"] * bool(out) + [rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for v in names:
            g = R.pick(data, tag="m", variant=v, clc=clc, rl=False, ensemble=False)
            if not g:
                continue
            flips = [np.mean([R.boxes(r, k, "flipped") for k in ("seen", "unseen")]) for r in g]
            out.append(" & ".join([
                R.NAMES[v].split(",")[0], str(len(g)),
                R.cell([r["CIDEr-D"] for r in g]), R.cell([r["METEOR"] for r in g]),
                R.cell([r["accuracy"]["human"] for r in g]), R.cell([R.boxes(r, "seen") for r in g]),
                R.cell([R.boxes(r, "unseen") for r in g]), R.cell([r["accuracy"]["vsr_held_out"] for r in g]),
                R.cell(flips)]) + r" \\")
    return "\n".join(out)


def metric(study, parts):
    with open(study) as f:
        data = json.load(f)
    with open(parts) as f:
        relation = json.load(f)["Relation"]
    sign = lambda x: f"$-{abs(x):.2f}$" if round(x, 2) < 0 else f"{abs(x):.2f}"
    out = []

    def add(name, mean, direction, wrong, free):
        out.append(" & ".join([name, *(f"{mean[k]:.2f}" for k in ("original", "synonym", "reversed", "wrong object")),
                               "--" if direction is None else f"{sign(direction[0])} ({sign(direction[1])} to {sign(direction[2])})",
                               sign(wrong), "--" if free is None else f"{free:.1f}"]) + r" \\")

    for name, v in data.items():
        m = v["mean"]
        add(name, m, v.get("direction"), v.get("object", m["wrong object"] - m["original"]), v.get("no loss when reversed"))
        if name == "SPICE":
            add("SPICE, relations", relation["mean"], relation["direction"], relation["object"], relation["no_loss"])
    return "\n".join(out)


PUBLISHED = (
    ("Up-Down", "anderson2018bottom", "regions", "79.8 36.3 27.7 56.9 120.1 21.4"),
    ("GCN-LSTM", "yao2018exploring", "regions", "80.5 38.2 28.5 58.3 127.6 22.0"),
    ("ORT", "herdade2019image", "regions", "80.5 38.6 28.7 58.4 128.3 22.6"),
    ("AoANet", "huang2019attention", "regions", "80.2 38.9 29.2 58.8 129.8 22.4"),
    ("Meshed-memory", "cornia2020meshed", "regions", "80.8 39.1 29.2 58.6 131.2 22.6"),
    ("X-LAN", "pan2020x", "regions", "80.8 39.5 29.5 59.2 132.0 23.4"),
    ("X-Transformer", "pan2020x", "regions", "80.9 39.7 29.5 59.1 132.8 23.4"),
    ("DRT", "song2021direction", "regions", "81.7 40.4 29.5 59.3 133.2 23.3"),
    ("DLCT", "luo2021dual", "regions, grid", "81.4 39.8 29.5 59.1 133.8 23.0"),
    ("VRST", "piao2025visual", "regions, grid", "82.6 40.6 30.0 60.0 138.9 23.7"),
    None,
    ("Transformer", "barraco2023little", "CLIP ViT-L/14", "83.4 42.0 30.0 60.6 140.3 23.5"),
    ("CaMEL", "barraco2022camel", "CLIP", "82.8 41.3 30.2 60.1 140.6 23.9"),
    ("PMA-Net", "barraco2023little", "CLIP ViT-L/14", "83.8 43.0 30.6 61.1 144.1 24.0"),
    ("PTSN", "zeng2022progressive", "Swin-L, fine-tuned", "83.6 41.7 30.4 60.2 144.2 23.7"),
    ("GRIT", "nguyen2022grit", "both, fine-tuned", "84.2 42.4 30.6 60.7 144.2 24.3"),
    ("CSA-Net", "li2024cascade", "regions, prompts", "-- -- -- -- 145.2 --"),
    None,
    "ours",
    None,
    ("GIT", "wang2022git", "0.8 billion pairs", "-- 44.1 32.2 -- 151.1 26.3"),
    ("OFA", "wang2022ofa", "20 million pairs", "-- 44.9 32.5 -- 154.9 26.6"),
    ("mPLUG", "li2022mplug", "14 million pairs", "-- 46.5 32.0 -- 155.1 26.0"),
)
PRETRAINED = (("BLIP-L", "li2022blip", (97.6, 65.2, 68.4, 48.6, 52.2, 75.2)), ("GIT-L", "wang2022git", (95.1, 61.0, 55.5, 49.2, 50.4, 60.3)))


def stages(data, line):
    out = []
    for rl in (False, True):
        for v, clc in FULL:
            g = R.pick(data, tag="f", variant=v, clc=clc, rl=rl, ensemble=False)
            if g:
                out.append(line(label(v, clc), g))
        out.append(r"\midrule")
    for v, clc in FULL:
        g = R.pick(data, tag="f", variant=v, clc=clc, ensemble=True)
        if g:
            out.append(line(label(v, clc) + ", ens.", g))
    return out


def full(data):
    seeds = lambda g: "3" if g[0]["ensemble"] else str(len(g))
    return "\n".join(stages(data, lambda n, g: " & ".join([n, seeds(g), *(R.cell([r[m] for r in g]) for m in R.METRICS)]) + r" \\"))


def direction(data, controls=()):
    keys = ["boxes_vertical_seen", "boxes_vertical_unseen", "boxes_horizontal_seen", "boxes_horizontal_unseen", "vsr_held_out"]
    noun = {r["name"]: r["OBJECT"][1] for r in R.written(*controls) if "OBJECT" in r} if controls else {}
    flips = lambda r: np.mean([R.boxes(r, k, "flipped") for k in ("seen", "unseen")])
    part = lambda k: lambda r: r["accuracy"][k]
    columns = [part("human"), lambda r: noun.get(r["name"], float("nan")), *map(part, keys), flips]
    out = stages(data, lambda n, g: " & ".join([n, *(R.cell([c(r) for r in g]) for c in columns)]) + r" \\")
    out.append(r"\midrule")
    for name, cite, (human, *rest) in PRETRAINED:
        out.append(" & ".join([rf"{name} \citep{{{cite}}}", f"{human:.1f}", "--", *(f"{x:.1f}" for x in rest), "--"]) + r" \\")
    return "\n".join(out)


def published(data):
    out = []
    for row in PUBLISHED:
        if row is None:
            out.append(r"\midrule")
        elif row == "ours":
            for name, v, clc in (("ORT, this work", "ort", False), ("Signed + CLC, this work", "signed", True)):
                g = R.pick(data, tag="f", variant=v, clc=clc, rl=True, ensemble=False)
                out.append(" & ".join([name, r"SigLIP\,2, both", *(R.cell([np.mean([r[m] for r in g])]) for m in R.METRICS)]) + r" \\")
        else:
            name, cite, features, values = row
            out.append(" & ".join([rf"{name} \citep{{{cite}}}", features, *values.split()]) + r" \\")
    return "\n".join(out)


SHOWN = (("Regions only, cross-entropy", "m", False, (("none", False), ("ort", False), ("signed", False), ("signed_t", False), ("ort", True), ("discrete", True), ("gate", True), ("signed", True))),
         ("Regions and grid, cross-entropy", "f", False, FULL), ("Regions and grid, self-critical training", "f", True, FULL))
COLUMNS = ("a left/right", "b left/right", "a on/under", "b front/behind")


def whatsup(data):
    out = []
    for title, tag, rl, variants in SHOWN:
        lines = []
        for v, clc in variants:
            g = R.pick(data, tag=tag, variant=v, clc=clc, rl=rl, ensemble=False)
            if not g:
                continue
            cells = [R.cell([r["right"][c] for r in g]) if all(c in r["right"] for r in g) else "--" for c in COLUMNS]
            both = R.cell([np.mean([r["pairs"][c] for c in COLUMNS[:2]]) for r in g])
            name = "Signed, reversed captions" if v == "signed_t" else label(v, clc)
            lines.append(" & ".join([name, str(len(g)), *cells, both]) + r" \\")
        if lines:
            out += [r"\midrule"] * bool(out) + [rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}} \\", *lines]
    return "\n".join(out)


WRITERS = (("m", False, (("ort", False), ("discrete", False), ("signed", False), ("signed_t", False), ("discrete", True), ("gate", True), ("signed", True))),
           ("f", False, FULL[1:]), ("f", True, FULL[1:]))


def captions(data):
    training = lambda v, clc: "reversed captions" if v == "signed_t" else "CLC" if clc else "none"
    out = [" & ".join(["Human captions", "", f"{r['STATED'][2]:.0f}", f"{r['STATED'][3]:.1f}", "--", "--", "--", "--"]) + r" \\"
           for r in data if r["human"]][:1]
    for tag, rl, variants in WRITERS:
        lines = []
        for v, clc in variants:
            g = [r for r in data if not r["human"] and (r["tag"], r["rl"], r["variant"], r["clc"], r["ensemble"]) == (tag, rl, v, clc, False)]
            if not g:
                continue
            again = [r["REWRITE"] for r in g if "REWRITE" in r]
            cells = [f"{np.mean([x[0] for x in again]):.0f}", *(R.cell([x[k] for x in again]) for k in (1, 2, 3))] if again else ["--"] * 4
            name = "ORT" if v == "ort" else R.NAMES[v].split(",")[0]
            count = np.mean([r["STATED"][2] for r in g])
            right = R.cell([r["STATED"][3] for r in g]) if count >= 5 else "--"
            lines.append(" & ".join([name, training(v, clc), f"{count:.0f}", right, *cells]) + r" \\")
        if lines:
            title = {("m", False): "Regions, cross-entropy", ("f", False): "Regions and grid, cross-entropy",
                     ("f", True): "Regions and grid, self-critical training"}[tag, rl]
            out += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{title}}}}} \\", *lines]
    return "\n".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("metric", "mechanism", "full", "direction", "published", "captions", "whatsup"))
    p.add_argument("out")
    p.add_argument("--logs", nargs="+", required=True)
    p.add_argument("--spice")
    p.add_argument("--controls", nargs="*", default=[])
    a = p.parse_args()
    if a.what == "metric":
        text = metric(*a.logs)
    elif a.what == "whatsup":
        text = whatsup(R.whatsup(*a.logs))
    elif a.what == "captions":
        text = captions(R.written(*a.logs))
    elif a.what == "direction":
        text = direction(R.rows(*a.logs), a.controls)
    else:
        text = globals()[a.what](R.rows(*a.logs, spice=a.spice))
    text = bold(text, a.what)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(text + "\n")
    print(text)
