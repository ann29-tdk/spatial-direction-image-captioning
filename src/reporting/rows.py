import hashlib
import re

import numpy as np

METRICS = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D", "SPICE"]
PROBES = ["human", "boxes_vertical_seen", "boxes_horizontal_seen", "boxes_vertical_unseen", "boxes_horizontal_unseen",
          "vsr_held_out", "vsr_all"]
VARIANTS = ["none", "ort", "unsigned", "discrete", "gate", "signed"]
NAMES = {"none": "None", "ort": "Unsigned gate (ORT)", "unsigned": "Unsigned", "discrete": "Eight directions",
         "gate": "Signed gate", "signed": "Signed", "signed_t": "Signed, reversed captions only"}


def number(x):
    return float("nan") if x == "-" else float(x)


def read(path, tag="ROW"):
    lines, check = [], None
    for line in open(path):
        line = line.strip()
        if line.startswith(tag + " check "):
            check = line.split()[2:]
        elif line.startswith(tag + " "):
            lines.append(line[len(tag) + 1:])
    if not check:
        raise ValueError(f"{path}: no check line")
    if [str(len(lines)), hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]] != check:
        raise ValueError(f"{path}: {len(lines)} lines do not match the check {check}")
    return lines


def blocks(path, tag):
    lines, out = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(tag + " check "):
            if [str(len(lines)), hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]] != line.split()[2:]:
                raise ValueError(f"{path}: {len(lines)} lines do not match {line}")
            out += lines
            lines = []
        elif line.startswith(tag + " ") and " columns: " not in line:
            lines.append(line[len(tag) + 1:])
    if lines:
        raise ValueError(f"{path}: {len(lines)} lines of {tag} without a check")
    return out


GROUPS = {"a": ("a left/right", "a on/under"), "b": ("b front/behind", "b left/right")}


def whatsup(*paths):
    out = {}
    for path in paths:
        part = path.rsplit("_", 1)[1][0]
        for tag in ("WHATSUP", "WHATSUPFULL"):
            for line in blocks(path, tag):
                name, *cells = line.split(" | ")
                r = out.setdefault(name, dict(parts(name), right={}, flips={}, pairs={}))
                for group, c in zip(GROUPS[part][-len(cells):], cells):
                    r["right"][group], r["flips"][group], r["pairs"][group] = map(float, c.split())
    return list(out.values())


def parts(name):
    m = re.fullmatch(r"(\w)_(\w+?)(_c)?_(?:s(\d)(_rl)?_test|ensemble)", name)
    return dict(name=name, tag=m[1], variant=m[2], clc=bool(m[3]), seed=int(m[4]) if m[4] else None, rl=bool(m[5]),
                ensemble=name.endswith("ensemble"))


def written(*paths):
    out = {}
    for path in paths:
        for tag, width in (("STATED", 4), ("REWRITE", 5), ("OBJECT", 3)):
            for line in read(path, tag):
                name, *values = line.split()
                if len(values) != width:
                    raise ValueError(line)
                row = out.setdefault(name, dict(name=name, human=True) if name == "people" else dict(parts(name), human=False))
                row[tag] = [number(x) for x in values]
    return list(out.values())


def rows(*paths, spice=None):
    out, scores = [], {}
    if spice:
        scores = {line.split()[0]: float(line.split()[1]) for line in read(spice, "SPICE")}
    lines = [line for path in paths for line in read(path)]
    names = [line.split()[0] for line in lines]
    if len(set(names)) != len(names):
        raise ValueError("a run is listed twice")
    for line in lines:
        head, *blocks = [b.split() for b in line.split(" | ")]
        name, metrics = head[0], head[1:]
        if name.startswith("p_"):
            continue
        r = parts(name)
        r.update(zip(METRICS, map(number, metrics)))
        r["accuracy"] = dict(zip(PROBES, map(number, blocks[0])))
        r["flipped"] = dict(zip(PROBES, map(number, blocks[1])))
        r["said"], r["checked"], r["precision"] = map(number, blocks[2])
        r["SPICE"] = scores.get(name, r["SPICE"])
        out.append(r)
    return out


def tests(path):
    out = {}
    for line in read(path, "TEST"):
        pair, what, mean, low, high = line.split()
        out.setdefault(tuple(pair.split(":")), {})[what] = (float(mean), float(low), float(high))
    return out


def pick(data, **want):
    return [r for r in data if all(r[k] == v for k, v in want.items())]


def boxes(r, kind, key="accuracy"):
    return np.mean([r[key][f"boxes_{d}_{kind}"] for d in ("vertical", "horizontal")])


def cell(values, digits=1):
    v = np.array([x for x in values if x == x], float)
    if not len(v):
        return "--"
    text = f"{v.mean():.{digits}f}"
    return text + (rf"$\,\pm\,${v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")
