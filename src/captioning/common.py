import json
import math
import os
import time

import numpy as np

PAD, BOS, EOS, UNK = 0, 1, 2, 3
UP = ("on top of", "over", "above", "atop")
DOWN = ("under", "underneath", "below", "beneath")
REVERSE = {"above": "below", "below": "above", "over": "under", "under": "over",
           "on top of": "underneath", "underneath": "on top of", "atop": "beneath",
           "beneath": "atop", "left": "right", "right": "left"}
STRICT = tuple(p for p in UP + DOWN if p != "over")

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
          "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
          "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
          "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
          "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
          "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
          "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]
EXTRA = ["tree", "building", "house", "window", "door", "wall", "fence", "road", "sidewalk", "street sign",
         "street light", "pole", "bridge", "grass", "field", "beach", "sand", "water", "ocean wave", "river",
         "lake", "mountain", "hill", "rock", "snow", "cloud", "sky", "sun", "flower", "plant", "bush", "leaf",
         "shirt", "jacket", "pants", "shorts", "dress", "skirt", "hat", "helmet", "glasses", "sunglasses",
         "shoe", "glove", "scarf", "suit", "uniform", "wetsuit", "plate", "tray", "napkin", "pot", "pan",
         "stove", "cabinet", "counter", "drawer", "shelf", "table", "desk", "lamp", "mirror", "curtain",
         "blanket", "pillow", "towel", "rug", "carpet", "floor", "ceiling", "fireplace", "bathtub", "shower",
         "faucet", "computer monitor", "speaker", "camera", "paper", "box", "basket", "bag", "bucket",
         "statue", "painting", "poster", "flag", "banner", "tower", "tent", "ladder", "stairs", "platform",
         "railroad track", "fruit", "vegetable", "salad", "bread", "meat", "cheese", "french fries", "soup",
         "rice", "egg", "sauce", "coffee", "beer", "candle", "tennis court", "net", "ball", "ramp", "saddle",
         "trailer", "van", "tractor", "wheel", "license plate", "head", "hand", "face", "hair", "tail", "horn"]
SPOKEN = {"dining table": "table", "potted plant": "plant", "sports ball": "ball", "tv": "television",
          "hair drier": "hair dryer", "wine glass": "wine glass"}
FAMILY = {
    "person": "person man woman boy girl child kid lady guy baby player men women people",
    "bicycle": "bicycle bike", "motorcycle": "motorcycle motorbike", "airplane": "airplane plane jet",
    "bus": "bus", "train": "train", "truck": "truck", "boat": "boat", "car": "car", "bench": "bench",
    "bird": "bird", "cat": "cat kitten", "dog": "dog puppy", "horse": "horse", "sheep": "sheep", "cow": "cow",
    "elephant": "elephant", "bear": "bear", "zebra": "zebra", "giraffe": "giraffe", "umbrella": "umbrella",
    "suitcase": "suitcase luggage", "frisbee": "frisbee", "kite": "kite", "skateboard": "skateboard",
    "surfboard": "surfboard", "bottle": "bottle", "cup": "cup mug", "fork": "fork", "knife": "knife",
    "spoon": "spoon", "bowl": "bowl", "banana": "banana", "apple": "apple", "sandwich": "sandwich",
    "orange": "orange", "broccoli": "broccoli", "pizza": "pizza", "donut": "donut doughnut", "cake": "cake",
    "chair": "chair", "couch": "couch sofa", "bed": "bed", "dining table": "table", "toilet": "toilet",
    "tv": "tv television", "laptop": "laptop", "keyboard": "keyboard", "cell phone": "phone cellphone",
    "microwave": "microwave", "oven": "oven stove", "sink": "sink", "refrigerator": "refrigerator fridge",
    "book": "book", "clock": "clock", "vase": "vase"}
WORD2CAT = {w: c for c, words in FAMILY.items() for w in words.split()}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def article(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def find_phrases(tokens, names):
    hits = []
    for name in names:
        p = name.split()
        for k in range(len(tokens) - len(p) + 1):
            if tokens[k:k + len(p)] == p:
                hits.append((k, name))
    return hits


def reverse_caption(tokens, names=STRICT):
    hits = find_phrases(tokens, UP + DOWN)
    if len(hits) != 1 or hits[0][1] not in names:
        return None
    k, name = hits[0]
    return tokens[:k] + REVERSE[name].split() + tokens[k + len(name.split()):], name


class Vocab:
    def __init__(self, words, model_size):
        self.words = ["<pad>", "<bos>", "<eos>", "<unk>"] + list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.model_size = model_size

    def full(self, tokens):
        return [self.index.get(w, UNK) for w in tokens]

    def encode(self, tokens, max_len):
        ids = [self.index.get(w, UNK) for w in tokens[:max_len]]
        return [BOS] + [i if i < self.model_size else UNK for i in ids] + [EOS]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                out.append(self.words[i])
        return out


def relation_of(a, b, tol=0.1, need=0.3):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    w, h = min(ax2 - ax1, bx2 - bx1), min(ay2 - ay1, by2 - by1)
    if w <= 0 or h <= 0:
        return None
    ox = (min(ax2, bx2) - max(ax1, bx1)) / w
    oy = (min(ay2, by2) - max(ay1, by1)) / h
    if ox <= tol and oy >= need:
        return "left" if ax1 + ax2 < bx1 + bx2 else "right"
    if oy <= tol and ox >= need:
        return "above" if ay1 + ay2 < by1 + by2 else "below"
    return None


TEMPLATES = {
    "seen": {"left": "{A} to the left of {B}", "right": "{A} to the right of {B}",
             "above": "{A} above {B}", "below": "{A} below {B}"},
    "unseen": {"left": "there is {A} on the left side of {B}", "right": "there is {A} on the right side of {B}",
               "above": "{A} is over {B}", "below": "{A} is under {B}"}}
OPPOSITE = {"left": "right", "right": "left", "above": "below", "below": "above"}


def statement(a, b, rel, kind="seen"):
    a, b = SPOKEN.get(a, a), SPOKEN.get(b, b)
    t = TEMPLATES[kind]
    fill = dict(A=article(a), B=article(b))
    return t[rel].format(**fill).split(), t[OPPOSITE[rel]].format(**fill).split()


def pick_pairs(boxes, labels, min_area=0.005):
    n = len(labels)
    seen = {}
    for l in labels:
        seen[l] = seen.get(l, 0) + 1
    keep = [i for i in range(n) if seen[labels[i]] == 1 and
            (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]) >= min_area]
    out = []
    for x in range(len(keep)):
        for y in range(x + 1, len(keep)):
            r = relation_of(boxes[keep[x]], boxes[keep[y]])
            if r:
                out.append((keep[x], keep[y], r))
    return out


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)
