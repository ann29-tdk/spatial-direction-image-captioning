import argparse
import json
import os
import urllib.request
from collections import Counter

import numpy as np

from common import COCO80, EXTRA, load_json, log, save_json

VSR = "https://raw.githubusercontent.com/cambridgeltl/visual-spatial-reasoning/master/data/splits/random/{}.jsonl"
VSR_FLIP = {"above": "below", "below": "above", "over": "under", "under": "over", "on top of": "beneath",
            "beneath": "on top of", "left of": "right of", "right of": "left of",
            "at the left side of": "at the right side of", "at the right side of": "at the left side of"}
SPLITS = "https://raw.githubusercontent.com/peteanderson80/bottom-up-attention/master/data/genome/coco_splits/karpathy_{}_images.txt"


def find_coco(root):
    for base, dirs, _ in os.walk(root):
        if "train2017" in dirs and "val2017" in dirs and "annotations" in dirs:
            return base
        dirs[:] = [d for d in dirs if d not in ("train2017", "val2017", "test2017")]
    raise FileNotFoundError(f"no COCO 2017 folder under {root}")


def split_ids(name, folder):
    path = os.path.join(folder, f"karpathy_{name}_images.txt")
    if not os.path.exists(path):
        urllib.request.urlretrieve(SPLITS.format(name), path)
    with open(path) as f:
        return [int(line.split()[1]) for line in f if line.strip()]


def ground_truth(root, wanted):
    out = {i: [] for i in wanted}
    for part in ("train2017", "val2017"):
        path = os.path.join(root, "annotations", f"instances_{part}.json")
        if not os.path.exists(path):
            continue
        data = load_json(path)
        names = {c["id"]: c["name"] for c in data["categories"]}
        size = {im["id"]: (im["width"], im["height"]) for im in data["images"] if im["id"] in out}
        for a in data["annotations"]:
            if a["image_id"] in size and not a["iscrowd"]:
                w, h = size[a["image_id"]]
                x, y, bw, bh = a["bbox"]
                out[a["image_id"]].append([names[a["category_id"]], x / w, y / h, (x + bw) / w, (y + bh) / h])
    return out


def spatial_benchmark(row, first_held, folder):
    out = []
    for part in ("train", "dev", "test"):
        path = os.path.join(folder, f"vsr_{part}.jsonl")
        if not os.path.exists(path):
            urllib.request.urlretrieve(VSR.format(part), path)
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                i = int(r["image"].split(".")[0])
                if r["label"] == 1 and r["relation"] in VSR_FLIP and i in row and f" {r['relation']} " in r["caption"]:
                    bad = r["caption"].replace(f" {r['relation']} ", f" {VSR_FLIP[r['relation']]} ")
                    out.append([row[i], r["caption"], bad, r["relation"], int(row[i] >= first_held)])
    return out


def tokenize(captions):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    out = PTBTokenizer().tokenize({i: [{"caption": c}] for i, c in enumerate(captions)})
    return [out[i][0].split() for i in range(len(captions))]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--coco", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-ref", type=int, default=50)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-vsr", action="store_true")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    root = find_coco(a.coco)
    captions, where, detector_train = {}, {}, set()
    for part in ("train2017", "val2017"):
        data = load_json(os.path.join(root, "annotations", f"captions_{part}.json"))
        for im in data["images"]:
            where[im["id"]] = os.path.join(part, im["file_name"])
            if part == "train2017":
                detector_train.add(im["id"])
        for c in data["annotations"]:
            captions.setdefault(c["image_id"], []).append(c["caption"].replace("\n", " "))
    val, test = split_ids("val", a.out), split_ids("test", a.out)
    held = set(val) | set(test)
    train = sorted(i for i in where if i not in held and i in captions)
    val, test = [i for i in val if i in captions], [i for i in test if i in captions]
    if a.limit:
        train, val, test = train[:a.limit], val[:a.limit // 4 + 1], test[:a.limit // 4 + 1]
    ids = train + val + test
    overlap = {n: sum(i in detector_train for i in s) for n, s in (("val", val), ("test", test))}
    log("split", len(train), len(val), len(test), "in COCO train2017", overlap)
    raw = [c for i in ids for c in captions[i]]
    owner = np.array([r for r, i in enumerate(ids) for _ in captions[i]], np.int32)
    tokens = tokenize(raw)
    n_train = int((owner < len(train)).sum())
    counts = Counter(w for t in tokens[:n_train] for w in t)
    words = [w for w, _ in counts.most_common()]
    model_size = 4 + sum(c >= 5 for c in counts.values())
    rest = Counter(w for t in tokens[n_train:] for w in t if w not in counts)
    words += [w for w, _ in rest.most_common()]
    index = {w: k + 4 for k, w in enumerate(words)}
    caps = np.zeros((len(tokens), a.max_ref), np.uint16)
    for k, t in enumerate(tokens):
        ids_k = [index[w] for w in t[:a.max_ref]]
        caps[k, :len(ids_k)] = ids_k
    if len(words) + 4 >= 2 ** 16:
        raise ValueError("vocabulary does not fit uint16")
    np.savez(os.path.join(a.out, "captions.npz"), caps=caps, owner=owner)
    save_json(os.path.join(a.out, "raw.json"), {str(r): captions[ids[r]] for r in range(len(train), len(ids))})
    row = {i: r for r, i in enumerate(ids)}
    gt = ground_truth(root, val + test)
    save_json(os.path.join(a.out, "gt.json"), {str(row[i]): b for i, b in gt.items()})
    vsr = [] if a.skip_vsr else spatial_benchmark(row, len(train), a.out)
    if vsr:
        text = tokenize([c for v in vsr for c in v[1:3]])
        vsr = [[v[0], text[2 * k], text[2 * k + 1], v[3], v[4]] for k, v in enumerate(vsr)]
    save_json(os.path.join(a.out, "vsr.json"), vsr)
    log("ground-truth boxes", sum(map(len, gt.values())), "spatial benchmark statements", len(vsr),
        "on held-out images", sum(v[4] for v in vsr))
    save_json(os.path.join(a.out, "meta.json"), {
        "ids": ids, "files": [where[i] for i in ids], "root": root,
        "sizes": [len(train), len(val), len(test)], "words": words, "model_size": model_size,
        "names": COCO80 + EXTRA, "in_train2017": overlap})
    log("captions", len(tokens), "words", len(words), "model vocabulary", model_size)


if __name__ == "__main__":
    main()
