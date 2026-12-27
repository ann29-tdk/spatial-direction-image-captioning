import argparse
import collections
import os
import random
import re

import numpy as np
import torch

from common import DOWN, UP, find_phrases, load_json, save_json
from data import Batches, Store, reflect
from evaluate import forced_choice, load, probes, stated_directions
from model import search
from report import show
from train import Precision

GROUPS = {
    "person": ("man woman boy girl person child kid lady guy player skateboarder surfer skier snowboarder baby",
               "men women boys girls people children kids players"),
    "vehicle": ("bicycle bike car motorcycle airplane plane bus train truck boat",
                "bikes cars motorcycles planes buses trains trucks boats"),
    "animal": ("bird cat dog horse cow elephant bear zebra giraffe",
               "birds cats dogs horses cows elephants bears zebras giraffes sheep"),
    "item": ("umbrella suitcase tie frisbee snowboard ball kite skateboard surfboard bench clock vase book",
             "umbrellas suitcases kites benches books skis"),
    "kitchen": ("bottle glass cup bowl pizza sandwich cake",
                "bottles glasses cups bowls bananas apples oranges carrots pizzas sandwiches donuts"),
    "furniture": ("chair couch sofa bed table desk toilet", "chairs beds tables"),
    "device": ("tv television laptop keyboard phone microwave oven sink refrigerator", "laptops phones computers")}
NOUN = {w: (g, n) for g, forms in GROUPS.items() for n, words in enumerate(forms) for w in words.split()}
ARTICLES = {"a", "an", "the"}
STOPPERS = ARTICLES | set("of on in at to with and or over under underneath above below beneath atop by near for from is are".split())


def wrong_object(tokens, k, name, frequency, rng):
    end = k + len(name.split())
    slots = [j for j, w in enumerate(tokens) if w in NOUN and not k <= j < end]
    if not slots:
        return None
    j = rng.choice(slots)
    group, number = NOUN[tokens[j]]
    pool = [w for w, (g, n) in NOUN.items() if g != group and n == number and w not in tokens and frequency[w]]
    new = rng.choices(pool, [frequency[w] for w in pool])[0]
    out = list(tokens)
    out[j] = new
    if j and out[j - 1] in ("a", "an"):
        out[j - 1] = "an" if new[0] in "aeiou" else "a"
    return out


def object_items(store):
    rows, rng = store.rows["test"], random.Random(0)
    everything = range(store.start[rows[0]], store.start[rows[-1] + 1])
    frequency = collections.Counter(w for k in everything for w in store.tokens(k) if w in NOUN)
    items, kept = [], []
    for i, (row, good, _, axis) in enumerate(probes(store, "test")["human"]):
        k, name = find_phrases(good, UP + DOWN)[0]
        other = wrong_object(good, k, name, frequency, rng)
        if other:
            items.append((row, good, other, axis))
            kept.append(i)
    return items, np.array(kept)


@torch.no_grad()
def rewrite(model, store, rows, device, precision, turned, beam=5, batch=100):
    out = []
    for _, raw in Batches(store, rows, batch, model.tokens, False):
        feats = store.ready(raw, device)
        if turned:
            n = len(feats["box"])
            feats = reflect(feats, torch.arange(n, device=device), torch.ones(n, dtype=torch.long, device=device))
        with precision():
            out += [store.vocab.decode(i[1:]) for i in search([model], [model.encode(feats)], beam).tolist()]
    return out


def compare(before, after):
    first, second = stated_directions(before), stated_directions(after)
    if first is None:
        return None
    if second is None or {first[0], first[1]} != {second[0], second[1]}:
        return "other"
    same = first[0] == second[0]
    return "kept" if (first[2] == second[2]) == same else "switched"


def broken(tokens):
    ends = any(w in ARTICLES and after in STOPPERS for w, after in zip(tokens, tokens[1:] + ["of"]))
    twice = any(tokens[i:i + k] == tokens[i + k:i + 2 * k] for k in (1, 2, 3) for i in range(len(tokens) - 2 * k + 1))
    return ends or twice


def verdicts(store, gt, rows, texts):
    out = []
    for r, tokens in zip(rows, texts):
        s = stated_directions(tokens)
        if not s:
            continue
        a, b = [np.array([x[2] + x[4] for x in gt.get(str(int(r)), []) if x[0] == c]) for c in s[:2]]
        if not len(a) or not len(b):
            continue
        higher = a[:, None] < b[None]
        if higher.all() or not higher.any():
            out.append((int(r), int(len(a) == len(b) == 1), int(bool(higher.all()) == s[2])))
    return out


def share(found, single):
    hits = [ok for _, one, ok in found if one or not single]
    return f"{len(hits)} {100 * np.mean(hits):.1f}" if hits else "0 -"


def ratio(groups, rows, draws=2000):
    place = {int(r): i for i, r in enumerate(rows)}
    total = np.zeros((2, 2, len(rows)))
    for g, runs in enumerate(groups):
        for found in runs:
            for r, _, ok in found:
                total[g, 0, place[r]] += ok
                total[g, 1, place[r]] += 1
    pick = np.random.default_rng(0).integers(len(rows), size=(draws, len(rows)))
    part = np.stack([total[..., p].sum(-1) for p in pick])
    change = lambda t: 100 * (t[..., 0, 0] / t[..., 0, 1] - t[..., 1, 0] / t[..., 1, 1])
    return change(total.sum(-1)), *np.percentile(change(part), [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--objects", default="_test$")
    p.add_argument("--rewrite", default="signed.*_test$")
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision, store = Precision(device), Store(a.data, 20)
    test, gt = store.rows["test"], load_json(os.path.join(store.root, "gt.json"))
    where = {}
    for folder in a.runs:
        for name in sorted(os.listdir(folder)):
            if re.search("^[mf]_.*(_test|ensemble)$", name) and os.path.exists(os.path.join(folder, name, "result.json")):
                where[name] = folder
    texts = {n: [t.split() for t in load_json(os.path.join(f, n, "result_items.json"))["captions"]] for n, f in where.items()}
    said = {n: verdicts(store, gt, test, t) for n, t in texts.items()}
    owners = [int(r) for r in test for _ in range(store.start[r], store.start[r + 1])]
    people = [store.tokens(k) for k in range(store.start[test[0]], store.start[test[-1] + 1])]
    said["people"] = verdicts(store, gt, owners, people)
    show("STATED", [f"{n} {share(v, True)} {share(v, False)}" for n, v in said.items()])
    group = lambda n: re.sub(r"_s\d+", "", n)
    lines = []
    for pair in a.compare:
        sides = [[v for n, v in said.items() if group(n) == g] for g in pair.split(":")]
        if all(sides):
            lines.append(pair + " {:+.2f} {:+.2f} {:+.2f}".format(*ratio(sides, test)))
    show("SDIFF", lines)
    items, kept = object_items(store)
    result, objects, turns = {"items": [[r, " ".join(g), " ".join(b)] for r, g, b, _ in items]}, [], []
    faults = []
    for name, folder in where.items():
        tests = bool(re.search(a.objects, name)), bool(re.search(a.rewrite, name))
        path = load_json(os.path.join(folder, name, "result.json"))["checkpoint"]
        if not any(tests) or len(path) != 1:
            continue
        model = load(os.path.join(folder, *path[0].split("/")[-2:]), device)[0]
        entry = result.setdefault(name, {})
        if tests[0]:
            margin, _ = forced_choice([model], store, items, device, precision)
            direction = np.array(load_json(os.path.join(folder, name, "result_items.json"))["margins"]["human"][1])[kept]
            entry["object"], entry["direction"] = np.round(margin, 3).tolist(), direction.tolist()
            objects.append(f"{name} {len(items)} {100 * np.mean(margin > 0):.1f} {100 * np.mean(direction > 0):.1f}")
            print("OBJECT", objects[-1], flush=True)
        if tests[1]:
            pick = [i for i, t in enumerate(texts[name]) if stated_directions(t)]
            if not pick:
                continue
            same, turned = [rewrite(model, store, test[pick], device, precision, t) for t in (False, True)]
            agree = np.mean([x == texts[name][i] for x, i in zip(same, pick)])
            count = collections.Counter(filter(None, map(compare, same, turned)))
            n = sum(count.values())
            entry["rewritten"] = [[int(test[i]), " ".join(x), " ".join(y)] for i, x, y in zip(pick, same, turned)]
            for row, first, second in entry["rewritten"][:10]:
                print("TURNED", name, row, "|", first, "|", second, flush=True)
            turns.append(f"{name} {n} " + " ".join(f"{100 * count[k] / max(n, 1):.1f}" for k in ("switched", "kept", "other")) + f" {100 * agree:.1f}")
            print("REWRITE", turns[-1], flush=True)
            faults.append(f"{name} {len(pick)} " + " ".join(f"{100 * np.mean([broken(x) for x in part]):.1f}" for part in (same, turned)))
            print("BROKEN", faults[-1], flush=True)
        save_json(a.out, result)
    show("OBJECT", objects)
    show("REWRITE", turns)
    show("BROKEN", faults)


if __name__ == "__main__":
    main()
