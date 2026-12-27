import os
import queue
import shutil
import threading

import numpy as np
import torch

from common import COCO80, OPPOSITE, STRICT, Vocab, load_json, log, pick_pairs, reverse_caption, statement

SCALE = 5.0 / 127
FILES = ("grid", "region", "box", "label", "score", "count")


def localize(source, target, need):
    os.makedirs(target, exist_ok=True)
    for name in sorted(os.listdir(source)):
        a, b = os.path.join(source, name), os.path.join(target, name)
        if name.split(".")[0] == "grid" and not need:
            continue
        if os.path.isfile(a) and not (os.path.exists(b) and os.path.getsize(b) == os.path.getsize(a)):
            shutil.copyfile(a, b + ".part")
            os.replace(b + ".part", b)
    return target


class Store:
    def __init__(self, root, max_len=20):
        self.root, self.max_len = root, max_len
        self.meta = load_json(os.path.join(root, "meta.json"))
        self.vocab = Vocab(self.meta["words"], self.meta["model_size"])
        n_train, n_val, n_test = self.meta["sizes"]
        self.rows = {"train": np.arange(n_train), "val": np.arange(n_train, n_train + n_val),
                     "test": np.arange(n_train + n_val, n_train + n_val + n_test)}
        self.a = {k: np.load(os.path.join(root, k + ".npy"), mmap_mode="r") for k in FILES
                  if os.path.exists(os.path.join(root, k + ".npy"))}
        done = np.load(os.path.join(root, "done.npy"))
        if not done.all():
            raise RuntimeError(f"{int((~done).sum())} images have no features")
        for k in ("box", "label", "score", "count"):
            self.a[k] = np.array(self.a[k])
        cap = np.load(os.path.join(root, "captions.npz"))
        self.caps, self.owner = cap["caps"], cap["owner"]
        self.start = np.searchsorted(self.owner, np.arange(n_train + n_val + n_test + 1))
        size, limit = self.meta["model_size"], max_len
        body = self.caps[:, :limit].astype(np.int64)
        body[body >= size] = 3
        length = (body > 0).sum(1)
        self.enc = np.zeros((len(body), limit + 2), np.int64)
        self.enc[:, 0] = 1
        self.enc[:, 1:-1] = body
        self.enc[np.arange(len(body)), length + 1] = 2
        side = int(round(self.a["grid"].shape[1] ** 0.5)) if "grid" in self.a else 9
        c = (torch.arange(side) + 0.5) / side
        y, x = torch.meshgrid(c, c, indexing="ij")
        s = torch.full_like(x, 1 / side)
        self.cell = torch.stack([x, y, s, s], -1).view(1, -1, 4)
        self.grid_dim = self.a["grid"].shape[2] if "grid" in self.a else 0
        self.region_dim = self.a["region"].shape[2]

    def tokens(self, k):
        return [self.vocab.words[i] for i in self.caps[k] if i]

    def refs(self, rows, width, limit, eos):
        out = np.zeros((len(rows), width, limit + eos), np.int64)
        for j, r in enumerate(rows):
            block = self.caps[self.start[r]:min(self.start[r + 1], self.start[r] + width), :limit]
            out[j, :len(block), :block.shape[1]] = block
        if eos:
            n = (out[..., :limit] > 0).sum(-1)
            a, b = np.nonzero(n)
            out[a, b, n[a, b]] = 2
        return out

    def fetch(self, rows, tokens):
        order = np.argsort(rows)
        back = np.argsort(order)
        out = {}
        for name in ("grid", "region"):
            if name in self.a and not (name == "grid" and tokens == "region") and not (name == "region" and tokens == "grid"):
                out[name] = torch.from_numpy(self.a[name][rows[order]][back])
        out["box"] = torch.from_numpy(self.a["box"][rows])
        out["count"] = torch.from_numpy(self.a["count"][rows].astype(np.int64))
        return out

    def ready(self, raw, device):
        f = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
        for k in ("grid", "region"):
            if k in f:
                f[k] = f[k].float() * SCALE
        f["cell"] = self.cell.to(device).expand(len(f["box"]), -1, -1)
        return f

    def human_items(self, rows):
        out = {}
        for r in rows:
            for k in range(self.start[r], self.start[r + 1]):
                rev = reverse_caption(self.tokens(k), STRICT)
                if rev:
                    out.setdefault(int(r), []).append((self.tokens(k), rev[0], 1))
        return out

    def layout_items(self, rows, min_score=0.3):
        out = {}
        for r in rows:
            n = self.a["count"][r]
            keep = [i for i in range(n) if 0 <= self.a["label"][r, i] < len(COCO80) and self.a["score"][r, i] >= min_score]
            if len(keep) < 2:
                continue
            b = self.a["box"][r]
            corners = [(b[i, 0] - b[i, 2] / 2, b[i, 1] - b[i, 3] / 2, b[i, 0] + b[i, 2] / 2, b[i, 1] + b[i, 3] / 2) for i in keep]
            pairs = [(COCO80[self.a["label"][r, keep[x]]], COCO80[self.a["label"][r, keep[y]]], rel)
                     for x, y, rel in pick_pairs(corners, [int(self.a["label"][r, i]) for i in keep])]
            if pairs:
                out[int(r)] = pairs
        return out


class Batches:
    def __init__(self, store, rows, size, tokens, shuffle, rng=None, drop=False, ahead=6):
        self.store, self.rows, self.size, self.tokens = store, np.asarray(rows), size, tokens
        self.shuffle, self.rng, self.drop, self.ahead = shuffle, rng or np.random.default_rng(0), drop, ahead

    def __len__(self):
        return len(self.rows) // self.size if self.drop else -(-len(self.rows) // self.size)

    def __iter__(self):
        rows = self.rng.permutation(self.rows) if self.shuffle else self.rows
        chunks = [rows[s * self.size:(s + 1) * self.size] for s in range(len(self))]
        q, stop = queue.Queue(self.ahead), threading.Event()

        def work():
            try:
                for c in chunks:
                    raw = self.store.fetch(c, self.tokens)
                    if torch.cuda.is_available():
                        raw = {k: v.pin_memory() for k, v in raw.items()}
                    while not stop.is_set():
                        try:
                            q.put((c, raw), timeout=1)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                q.put(None)
            except BaseException as e:
                q.put(e)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()


class Contrast:
    def __init__(self, store, rows, seed, items=32, human=16):
        self.store, self.items, self.human = store, items, human
        self.rng = np.random.default_rng(seed)
        self.words = store.human_items(rows)
        self.boxes = store.layout_items(rows)
        log("directional captions", sum(map(len, self.words.values())), "in", len(self.words), "images; layout pairs",
            sum(map(len, self.boxes.values())), "in", len(self.boxes), "images")

    def sample(self, rows):
        where, good, bad, axis = [], [], [], []
        order = self.rng.permutation(len(rows))
        for j in order:
            options = self.words.get(int(rows[j]))
            if options and len(where) < self.human:
                c, r, a = options[self.rng.integers(len(options))]
                where.append(j), good.append(c), bad.append(r), axis.append(a)
        for j in order:
            options = self.boxes.get(int(rows[j]))
            if options and len(where) < self.items:
                x, y, rel = options[self.rng.integers(len(options))]
                if self.rng.random() < 0.5:
                    x, y, rel = y, x, OPPOSITE[rel]
                c, r = statement(x, y, rel)
                where.append(j), good.append(c), bad.append(r), axis.append(0 if rel in ("left", "right") else 1)
        if not where:
            return None
        v, m = self.store.vocab, self.store.max_len
        ids = np.zeros((len(where), 2, m + 2), np.int64)
        for i, pair in enumerate(zip(good, bad)):
            for k, c in enumerate(pair):
                e = v.encode(c, m)
                ids[i, k, :len(e)] = e
        return torch.tensor(np.array(where)), torch.from_numpy(ids), torch.tensor(axis)


def reflect(feats, where, axis):
    out = {k: v[where] for k, v in feats.items()}
    pick = torch.nn.functional.one_hot(axis, 4).to(feats["box"].dtype)[:, None]
    for k in ("box", "cell"):
        out[k] = out[k] * (1 - pick) + (1 - out[k]) * pick
    return out
