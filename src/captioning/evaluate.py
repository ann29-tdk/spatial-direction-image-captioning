import argparse
import os

import numpy as np
import torch

from common import DOWN, UP, WORD2CAT, find_phrases, load_json, log, pick_pairs, reverse_caption, save_json, statement
from data import Store, reflect
from model import Captioner
from train import Precision, captions, loglik


def load(path, device):
    s = torch.load(path, map_location="cpu", weights_only=False)
    model = Captioner(**s["config"])
    model.load_state_dict({k: v.float() for k, v in s["model"].items()})
    return model.to(device).eval(), s


@torch.no_grad()
def forced_choice(models, store, items, device, precision, batch=128):
    v, limit = store.vocab, store.max_len
    margin, mirrored = np.zeros(len(items)), np.zeros(len(items))
    order = np.argsort([i[0] for i in items], kind="stable")
    for s in range(0, len(items), batch):
        chunk = order[s:s + batch]
        rows = np.array([items[i][0] for i in chunk])
        ids = np.zeros((len(chunk), 2, limit + 2), np.int64)
        for j, i in enumerate(chunk):
            for k in (0, 1):
                e = v.encode(items[i][1 + k], limit)
                ids[j, k, :len(e)] = e
        ids = torch.from_numpy(ids).to(device).flatten(0, 1)
        axis = torch.tensor([items[i][3] for i in chunk], device=device)
        feats = store.ready(store.fetch(rows, models[0].tokens), device)
        turned = reflect(feats, torch.arange(len(chunk), device=device), axis)
        with precision():
            a = sum(loglik(m, ids, m.encode(feats)) for m in models).view(-1, 2) / len(models)
            b = sum(loglik(m, ids, m.encode(turned)) for m in models).view(-1, 2) / len(models)
        margin[chunk] = (a[:, 0] - a[:, 1]).cpu().numpy()
        mirrored[chunk] = (b[:, 0] - b[:, 1]).cpu().numpy()
    return margin, mirrored


def probes(store, part="test"):
    rows = store.rows[part]
    out = {"human": [(int(r), c, w, 1) for r, items in store.human_items(rows).items() for c, w, _ in items]}
    gt = load_json(os.path.join(store.root, "gt.json"))
    rng = np.random.default_rng(0)
    pairs = []
    for r in rows:
        boxes = gt.get(str(int(r)), [])
        for x, y, rel in pick_pairs([b[1:] for b in boxes], [b[0] for b in boxes], 0.01):
            if rng.random() < 0.5:
                x, y, rel = y, x, {"left": "right", "right": "left", "above": "below", "below": "above"}[rel]
            pairs.append((int(r), boxes[x][0], boxes[y][0], rel))
    for kind in ("seen", "unseen"):
        for name, group in (("vertical", ("above", "below")), ("horizontal", ("left", "right"))):
            out[f"boxes_{name}_{kind}"] = [(r, *statement(a, b, rel, kind), int(name == "vertical"))
                                           for r, a, b, rel in pairs if rel in group]
    vsr = load_json(os.path.join(store.root, "vsr.json"))
    for name, held in (("vsr_held_out", 1), ("vsr_all", None)):
        out[name] = [(r, good, bad, int("left" not in rel and "right" not in rel)) for r, good, bad, rel, h in vsr
                     if held is None or h == held]
    return out


def stated_directions(tokens):
    hits = find_phrases(tokens, UP + DOWN)
    if len(hits) != 1:
        return None
    k, name = hits[0]
    before = [WORD2CAT[w] for w in tokens[:k] if w in WORD2CAT]
    after = [WORD2CAT[w] for w in tokens[k + len(name.split()):] if w in WORD2CAT]
    if not before or not after or before[-1] == after[0]:
        return None
    return before[-1], after[0], name in UP


def directional_precision(store, rows, texts):
    gt = load_json(os.path.join(store.root, "gt.json"))
    right = []
    for r, tokens in zip(rows, texts):
        s = stated_directions(tokens)
        if not s:
            continue
        boxes = gt.get(str(int(r)), [])
        a, b = [x for x in boxes if x[0] == s[0]], [x for x in boxes if x[0] == s[1]]
        if len(a) == 1 and len(b) == 1:
            higher = a[0][2] + a[0][4] < b[0][2] + b[0][4]
            right.append(int(higher == s[2]))
    return right


def coco_metrics(raw, texts, spice):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    tok = PTBTokenizer()
    gts = tok.tokenize({i: [{"caption": c} for c in r] for i, r in enumerate(raw)})
    res = tok.tokenize({i: [{"caption": " ".join(t)}] for i, t in enumerate(texts)})
    out, per = {}, {}
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    out.update({f"BLEU-{k + 1}": b[k] for k in range(4)})
    out["METEOR"], per["METEOR"] = Meteor().compute_score(gts, res)
    out["ROUGE-L"], per["ROUGE-L"] = Rouge().compute_score(gts, res)
    out["CIDEr-D"], per["CIDEr-D"] = Cider().compute_score(gts, res)
    if spice:
        from pycocoevalcap.spice.spice import Spice
        out["SPICE"], detail = Spice().compute_score(gts, res)
        per["SPICE"] = [d["All"]["f"] for d in detail]
        for key in ("Relation", "Object"):
            f = np.array([d[key]["f"] for d in detail if key in d], float)
            out["SPICE " + key] = float(np.nanmean(f)) if len(f) else float("nan")
    return {k: 100 * float(x) for k, x in out.items()}, {k: [round(100 * float(x), 3) for x in v] for k, v in per.items()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part", choices=("val", "test"), default="test")
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--spice", action="store_true")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = Precision(device)
    loaded = [load(c, device) for c in a.checkpoint]
    models, saved = [m for m, _ in loaded], loaded[0][1]
    store = Store(a.data, saved["config"]["max_len"])
    rows = store.rows[a.part]
    texts = [store.vocab.decode(i[1:]) for i in captions(models, store, rows, device, precision, a.beam).tolist()]
    raw = load_json(os.path.join(store.root, "raw.json"))
    metrics, per = coco_metrics([raw[str(int(r))] for r in rows], texts, a.spice)
    result = {"checkpoint": a.checkpoint, "config": saved["config"], "args": saved["args"], "val_cider": saved["val_cider"],
              "epoch": saved["epoch"], "part": a.part, "beam": a.beam, "metrics": metrics, "probe": {}}
    margins = {}
    for name, items in probes(store, a.part).items():
        if not items:
            continue
        m, r = forced_choice(models, store, items, device, precision)
        margins[name] = [[int(i[0]) for i in items], [round(float(x), 4) for x in m], [round(float(x), 4) for x in r]]
        result["probe"][name] = {"n": len(items), "accuracy": 100 * float((m > 0).mean()),
                                 "flipped": 100 * float(((m > 0) != (r > 0)).mean()),
                                 "layout_effect": float(np.abs(m - r).mean())}
    right = directional_precision(store, rows, texts)
    said = sum(1 for t in texts if find_phrases(t, UP + DOWN))
    result["directional"] = {"captions_with_direction": said, "checked": len(right),
                             "precision": 100 * float(np.mean(right)) if right else None}
    save_json(a.out, result)
    save_json(a.out.replace(".json", "_items.json"), {"captions": [" ".join(t) for t in texts], "per_image": per,
                                                      "margins": margins, "directional": right})
    log(a.out, {k: round(v, 2) for k, v in metrics.items()})
    log(a.out, {k: (v["n"], round(v["accuracy"], 1), round(v["flipped"], 1)) for k, v in result["probe"].items()}, result["directional"])


if __name__ == "__main__":
    main()
