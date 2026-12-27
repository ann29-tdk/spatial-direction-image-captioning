import argparse
import collections
import math
import os
import random

import numpy as np
import torch

from common import DOWN, UP, find_phrases, load_json, log, save_json
from controls import NOUN, wrong_object
from prepare import find_coco, split_ids, tokenize
from reward import CiderD

REVERSED = {"above": "below", "below": "above", "over": "under", "under": "over", "on top of": "underneath",
            "underneath": "on top of", "atop": "beneath", "beneath": "atop"}
SYNONYM = {"above": "over", "over": "above", "below": "under", "under": "below", "underneath": "beneath",
           "beneath": "underneath", "on top of": "atop", "atop": "on top of"}
ORDER = ["original", "synonym", "reversed", "wrong object"]


def swap(tokens, k, name, new):
    return tokens[:k] + new.split() + tokens[k + len(name.split()):]


def build(words, seed=0):
    rng = random.Random(seed)
    frequency = collections.Counter(w for caps in words.values() for t in caps for w in t if w in NOUN)
    rows = []
    for image, caps in words.items():
        for c, t in enumerate(caps):
            hits = find_phrases(t, UP + DOWN)
            if len(hits) != 1:
                continue
            k, name = hits[0]
            other = wrong_object(t, k, name, frequency, rng)
            if other is None:
                continue
            made = {p: swap(t, k, name, p) for p in UP + DOWN}
            rows.append({"image": image, "phrase": name, "refs": [r for j, r in enumerate(caps) if j != c],
                         "made": made, "wrong object": other})
    return rows


def cider(rows, words):
    index = {}
    number = lambda t: [index.setdefault(w, len(index) + 4) for w in t]
    caps = [number(t) for c in words.values() for t in c]
    owner = [i for i, c in enumerate(words.values()) for _ in c]
    groups = [([number(t) for t in candidates(r)], [number(t) for t in r["refs"]]) for r in rows]
    width = max(max(map(len, caps)), max(len(t) for g in groups for side in g for t in side))

    def pad(sentences, count):
        out = torch.zeros(count, width, dtype=torch.long)
        for i, s in enumerate(sentences):
            out[i, :len(s)] = torch.tensor(s)
        return out

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = CiderD(pad(caps, len(caps)), torch.tensor(owner), len(index) + 4, device)
    most = max(len(r) for _, r in groups)
    out = []
    for s in range(0, len(groups), 64):
        part = groups[s:s + 64]
        out.append(scorer.score(torch.stack([pad(h, len(h)) for h, _ in part]).to(device),
                                torch.stack([pad(r, most) for _, r in part]).to(device)).cpu())
    return 100 * torch.cat(out).numpy()


def candidates(row):
    return [row["made"][p] for p in UP + DOWN] + [row["wrong object"]]


def flat(rows):
    gts, res = {}, {}
    for r in rows:
        refs = [" ".join(t) for t in r["refs"]]
        for t in candidates(r):
            gts[len(gts)], res[len(res)] = refs, [" ".join(t)]
    return gts, res


def clip_scores(rows, files, name, batch=64):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tool = CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name)
    images = sorted({r["image"] for r in rows})
    texts = sorted({" ".join(t) for r in rows for t in candidates(r) + r["refs"]})

    def unit(x):
        x = x if torch.is_tensor(x) else x.pooler_output
        return (x / x.norm(dim=-1, keepdim=True)).float().cpu()

    with torch.no_grad():
        see, say = [], []
        for s in range(0, len(images), batch):
            pics = [Image.open(files[i]).convert("RGB") for i in images[s:s + batch]]
            see.append(unit(model.get_image_features(**tool(images=pics, return_tensors="pt").to(device))))
        for s in range(0, len(texts), 256):
            t = tool(text=["A photo depicts " + x for x in texts[s:s + 256]], padding=True, truncation=True, return_tensors="pt")
            say.append(unit(model.get_text_features(**t.to(device))))
    see, say = dict(zip(images, torch.cat(see))), dict(zip(texts, torch.cat(say)))
    plain, ref = [], []
    for r in rows:
        refs = torch.stack([say[" ".join(t)] for t in r["refs"]])
        for t in candidates(r):
            v = say[" ".join(t)]
            a, b = 2.5 * max(0.0, float(see[r["image"]] @ v)), max(0.0, float((refs @ v).max()))
            plain.append(a)
            ref.append(2 * a * b / (a + b) if a + b else 0.0)
    return 100 * np.array(plain), 100 * np.array(ref)


def cost(score, rows, frequency, draws=4000):
    names = UP + DOWN
    n, m = len(rows), len(names)
    keep = np.array([[p != r["phrase"] for p in names] for r in rows])
    wrong = np.array([[(p in UP) != (r["phrase"] in UP) for p in names] for r in rows], float)
    common = np.tile(np.log([frequency[p] for p in names]), (n, 1))
    length = np.array([[len(r["made"][p]) for p in names] for r in rows], float)
    inner = lambda v: np.where(keep, v - (v * keep).sum(1, keepdims=True) / keep.sum(1, keepdims=True), 0)
    x = np.stack([inner(v) for v in (wrong, common, length)], -1)
    y = inner(score[:, :m])
    images, inverse = np.unique([r["image"] for r in rows], return_inverse=True)
    xx = np.zeros((len(images), 3, 3))
    xy = np.zeros((len(images), 3))
    np.add.at(xx, inverse, np.einsum("npa,npb->nab", x, x))
    np.add.at(xy, inverse, np.einsum("npa,np->na", x, y))
    rng = np.random.default_rng(0)
    fits = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(images), len(images)), minlength=len(images)).astype(float)
        fits.append(np.linalg.solve(np.tensordot(w, xx, 1), w @ xy)[0])
    return [float(np.linalg.solve(xx.sum(0), xy.sum(0))[0]), *np.percentile(fits, [2.5, 97.5]).tolist()]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--coco", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clip", default="openai/clip-vit-base-patch32")
    p.add_argument("--skip", nargs="*", default=[])
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    root = find_coco(a.coco)
    test = set(split_ids("test", a.out))
    raw, files = {}, {}
    for part in ("train2017", "val2017"):
        data = load_json(os.path.join(root, "annotations", f"captions_{part}.json"))
        files.update({im["id"]: os.path.join(root, part, im["file_name"]) for im in data["images"] if im["id"] in test})
        for c in data["annotations"]:
            if c["image_id"] in test:
                raw.setdefault(c["image_id"], []).append(c["caption"].replace("\n", " "))
    ids = sorted(raw)
    tokens = iter(tokenize([c for i in ids for c in raw[i]]))
    words = {i: [next(tokens) for _ in raw[i]] for i in ids}
    rows = build(words)
    frequency = collections.Counter(n for caps in words.values() for n in {n for t in caps for _, n in find_phrases(t, UP + DOWN)})
    log("images", len(ids), "candidates", len(rows), "from", len({r["image"] for r in rows}), "images", dict(frequency))
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    gts, res = flat(rows)
    size = len(UP + DOWN) + 1
    table = {"ROUGE-L": 100 * np.array(Rouge().compute_score(gts, res)[1]),
             "METEOR": 100 * np.array(Meteor().compute_score(gts, res)[1]), "CIDEr-D": cider(rows, words).ravel()}
    if "spice" not in a.skip:
        from pycocoevalcap.spice.spice import Spice
        detail = Spice().compute_score(gts, res)[1]
        table["SPICE"] = 100 * np.array([d["All"]["f"] for d in detail])
    if "clip" not in a.skip:
        table["CLIP-S"], table["RefCLIP-S"] = clip_scores(rows, files, a.clip)
    names = UP + DOWN
    column = {"original": [names.index(r["phrase"]) for r in rows], "synonym": [names.index(SYNONYM[r["phrase"]]) for r in rows],
              "reversed": [names.index(REVERSED[r["phrase"]]) for r in rows], "wrong object": [size - 1] * len(rows)}
    result = {"captions": len(rows), "images": len({r["image"] for r in rows}), "metrics": {}}
    bleu = {}
    for c in ORDER:
        pick = {i: res[i * size + column[c][i]] for i in range(len(rows))}
        bleu[c] = 100 * Bleu(4).compute_score({i: gts[i * size] for i in range(len(rows))}, pick, verbose=0)[0][3]
    result["metrics"]["BLEU-4"] = {"mean": bleu}
    for m, v in table.items():
        v = v.reshape(len(rows), size)
        mean = {c: float(v[np.arange(len(rows)), column[c]].mean()) for c in ORDER}
        drop = v[np.arange(len(rows)), column["original"]] - v[np.arange(len(rows)), column["reversed"]]
        result["metrics"][m] = {"mean": mean, "direction": cost(v, rows, frequency), "object": mean["wrong object"] - mean["original"],
                                "no loss when reversed": 100 * float((drop <= 1e-6).mean())}
    for m, v in result["metrics"].items():
        log(m, {k: ({x: round(y, 2) for x, y in w.items()} if isinstance(w, dict) else np.round(w, 2).tolist()) for k, w in v.items()})
    save_json(os.path.join(a.out, "metric_study.json"), result)


if __name__ == "__main__":
    main()
