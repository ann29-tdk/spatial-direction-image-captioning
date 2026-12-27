import argparse
import hashlib
import json
import os
import re

import numpy as np

METRICS = ("BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D", "SPICE")
PROBES = ("human", "boxes_vertical_seen", "boxes_horizontal_seen", "boxes_vertical_unseen", "boxes_horizontal_unseen",
          "vsr_held_out", "vsr_all")


def load(path):
    with open(path) as f:
        return json.load(f)


def collect(folder):
    out = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name, "result.json")
        if os.path.exists(path):
            out[name] = load(path), load(path.replace(".json", "_items.json"))
    return out


def group(name):
    return re.sub(r"_s\d+", "", name)


def spread(values):
    v = np.array(values, float)
    return f"{v.mean():.1f}" + (f"±{v.std(ddof=1):.1f}" if len(v) > 1 else "")


def bootstrap(a, b, images, draws=2000, seed=0):
    a, b, images = np.asarray(a, float), np.asarray(b, float), np.asarray(images)
    keys, inverse = np.unique(images, return_inverse=True)
    total = np.bincount(inverse, a - b, len(keys))
    size = np.bincount(inverse, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(keys), size=(draws, len(keys)))
    means = total[pick].sum(1) / size[pick].sum(1)
    return total.sum() / size.sum(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def show(tag, lines):
    for line in lines:
        print(tag, line, flush=True)
    print(tag, "check", len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12], flush=True)


def row_of(name, r):
    m, p, d = r["metrics"], r["probe"], r["directional"]
    n = lambda x, k=2: "-" if x is None else f"{x:.{k}f}"
    return " ".join([name, *(n(m.get(k)) for k in METRICS), "|", *(n(p[k]["accuracy"], 1) if k in p else "-" for k in PROBES), "|",
                     *(n(p[k]["flipped"], 1) if k in p else "-" for k in PROBES), "|",
                     str(d["captions_with_direction"]), str(d["checked"]), n(d["precision"], 1)])


def pooled(runs, key):
    return np.mean([key(r) for r in runs], 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--match", default="")
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--out")
    a = p.parse_args()
    data = {}
    for folder in a.runs:
        data.update({k: v for k, v in collect(folder).items() if re.search(a.match, k)})
    print("columns", *METRICS, "| accuracy", *PROBES, "| flipped", *PROBES, "| said checked precision", flush=True)
    show("ROW", [row_of(name, r) for name, (r, _) in sorted(data.items())])
    if data:
        some = next(iter(data.values()))[0]["probe"]
        print("items", {k: v["n"] for k, v in some.items()}, flush=True)
    groups = {}
    for name, value in data.items():
        groups.setdefault(group(name), []).append(value)
    table = {}
    for g, runs in groups.items():
        row = {m: spread([r["metrics"][m] for r, _ in runs]) for m in METRICS if all(m in r["metrics"] for r, _ in runs)}
        row.update({k: spread([r["probe"][k]["accuracy"] for r, _ in runs]) for k in PROBES if all(k in r["probe"] for r, _ in runs)})
        row["flip"] = spread([np.mean([r["probe"][k]["flipped"] for k in PROBES[1:3]]) for r, _ in runs])
        d = [r["directional"] for r, _ in runs]
        row["said"] = spread([x["captions_with_direction"] for x in d])
        row["precision"] = spread([x["precision"] or 0 for x in d]) + f" of {np.mean([x['checked'] for x in d]):.0f}"
        table[g] = dict(seeds=len(runs), **row)
        print(g, "|", " | ".join(f"{k} {v}" for k, v in table[g].items()), flush=True)
    tests, lines = {}, []
    for pair in a.compare:
        x, y = pair.split(":")
        if x not in groups or y not in groups:
            print("missing", pair, flush=True)
            continue
        first, second = groups[x], groups[y]
        n = len(first[0][1]["per_image"]["CIDEr-D"])
        rows = {}
        for m in ("CIDEr-D", "METEOR", "ROUGE-L"):
            rows[m] = bootstrap(pooled(first, lambda r: r[1]["per_image"][m]), pooled(second, lambda r: r[1]["per_image"][m]), np.arange(n))
        for k in PROBES:
            if all(k in r[1]["margins"] for r in first + second):
                hit = lambda r: 100.0 * (np.array(r[1]["margins"][k][1]) > 0)
                rows[k] = bootstrap(pooled(first, hit), pooled(second, hit), first[0][1]["margins"][k][0])
        tests[pair] = rows
        lines += [f"{pair} {k} {v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}" for k, v in rows.items()]
    show("TEST", lines)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"table": table, "tests": tests}, f, indent=1)


if __name__ == "__main__":
    main()
