import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.ops import batched_nms, roi_align

from common import load_json, log

RANGE = 5.0


def arrays(folder, n, regions, side, grid_dim, region_dim, mode):
    spec = {"grid": ((n, side * side, grid_dim), np.int8), "region": ((n, regions, region_dim), np.int8),
            "box": ((n, regions, 4), np.float32), "label": ((n, regions), np.int16),
            "score": ((n, regions), np.float32), "count": ((n,), np.int16), "done": ((n,), np.bool_)}
    out = {}
    for name, (shape, dtype) in spec.items():
        path = os.path.join(folder, name + ".npy")
        if mode == "create" and not os.path.exists(path):
            np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape).flush()
        if mode != "create":
            out[name] = np.load(path, mmap_mode=mode)
    return out


def read(path):
    try:
        return decode_image(read_file(path), mode=ImageReadMode.RGB)
    except RuntimeError:
        from PIL import Image
        with Image.open(path) as im:
            return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)


class Detector:
    def __init__(self, path, device, size=640, conf=0.05, iou=0.7, keep=30):
        from ultralytics import YOLOWorld
        self.model = YOLOWorld(path).model.to(device).eval()
        self.half = device.type == "cuda"
        if self.half:
            self.model.half()
        self.size, self.conf, self.iou, self.keep, self.device = size, conf, iou, keep, device

    def __call__(self, images):
        batch = torch.full((len(images), 3, self.size, self.size), 114 / 255, device=self.device)
        meta = []
        for k, im in enumerate(images):
            h, w = im.shape[-2:]
            s = self.size / max(h, w)
            nh, nw = round(h * s), round(w * s)
            top, left = (self.size - nh) // 2, (self.size - nw) // 2
            small = F.interpolate(im[None], (nh, nw), mode="bilinear", antialias=s < 1, align_corners=False)[0]
            batch[k, :, top:top + nh, left:left + nw] = small
            meta.append((h, w, s, top, left))
        out = self.model(batch.half() if self.half else batch)
        out = (out[0] if isinstance(out, (tuple, list)) else out).float()
        results = []
        for pred, (h, w, s, top, left) in zip(out, meta):
            score, label = pred[4:].max(0)
            good = score > self.conf
            score, label, box = score[good], label[good], pred[:4, good].T
            box = torch.cat([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1)
            box = (box - torch.tensor([left, top, left, top], device=box.device)) / s
            box = torch.stack([box[:, 0].clamp(0, w), box[:, 1].clamp(0, h), box[:, 2].clamp(0, w), box[:, 3].clamp(0, h)], 1)
            good = (box[:, 2] - box[:, 0] > 4) & (box[:, 3] - box[:, 1] > 4)
            box, score, label = box[good], score[good], label[good]
            pick = batched_nms(box, score, label, 0.6)
            box, score, label = box[pick], score[pick], label[pick]
            pick = batched_nms(box, score, torch.zeros_like(label), self.iou)[:self.keep]
            results.append((box[pick], score[pick], label[pick]))
        return results


def vision(name, device):
    from transformers import SiglipVisionModel
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    return SiglipVisionModel.from_pretrained(name).to(device, dtype).eval()


class Pipeline:
    def __init__(self, grid, region, detector, device, side, regions, crop_batch=256):
        self.grid, self.region, self.detector, self.device = grid, region, detector, device
        self.side, self.regions, self.crop_batch = side, regions, crop_batch
        self.gs, self.rs = grid.config.image_size, region.config.image_size

    def grid_dim(self):
        return self.grid.config.hidden_size

    def region_dim(self):
        return self.region.config.hidden_size

    @torch.no_grad()
    def __call__(self, images):
        images = [im.to(self.device, non_blocking=True).float() / 255 for im in images]
        dtype = next(self.grid.parameters()).dtype
        square = torch.cat([F.interpolate(im[None], (self.gs, self.gs), mode="bilinear", antialias=True,
                                          align_corners=False) for im in images])
        h = self.grid(pixel_values=((square - 0.5) / 0.5).to(dtype)).last_hidden_state.float()
        s = int(round(h.size(1) ** 0.5))
        grid = F.adaptive_avg_pool2d(h.transpose(1, 2).reshape(len(images), -1, s, s), self.side).flatten(2).transpose(1, 2)
        found = self.detector(images)
        crops = []
        for k, (im, (box, score, label)) in enumerate(zip(images, found)):
            if len(box) == 0:
                hh, ww = im.shape[-2:]
                found[k] = (torch.tensor([[0.0, 0.0, ww, hh]], device=self.device),
                            torch.zeros(1, device=self.device), torch.full((1,), -1, device=self.device))
            crops.append(roi_align(im[None], [found[k][0]], self.rs, sampling_ratio=2, aligned=True))
        crops = ((torch.cat(crops) - 0.5) / 0.5).to(dtype)
        pooled = torch.cat([self.region(pixel_values=c).pooler_output.float() for c in crops.split(self.crop_batch)])
        return grid, list(pooled.split([len(f[0]) for f in found])), found, [im.shape[-2:] for im in images]


def quantize(x, mean, std):
    return ((x - mean) / std * (127 / RANGE)).round().clamp(-127, 127).to(torch.int8).cpu().numpy()


def calibrate(pipe, files, workers=8, batch=16):
    grids, regions = [], []
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(files), batch):
            g, r, _, _ = pipe(list(pool.map(read, files[s:s + batch])))
            grids.append(g.flatten(0, 1).cpu())
            regions.append(torch.cat(r).cpu())
    stats = {}
    for name, x in (("grid", torch.cat(grids)), ("region", torch.cat(regions))):
        stats[name + "_mean"] = x.mean(0).numpy()
        stats[name + "_std"] = x.std(0).clamp(min=1e-6).numpy()
    return stats


def run(pipe, folder, shard, shards, batch, workers, deadline=0.0):
    meta = load_json(os.path.join(folder, "meta.json"))
    store = arrays(folder, 0, 0, 0, 0, 0, "r+")
    stats = np.load(os.path.join(folder, "quant.npz"))
    q = {k: torch.from_numpy(stats[k]).to(pipe.device) for k in stats.files}
    rows = np.flatnonzero(~store["done"][:])
    rows = rows[rows % shards == shard]
    began, seen = time.time(), 0
    path = lambda r: os.path.join(meta["root"], meta["files"][r])
    chunks = [rows[s:s + batch] for s in range(0, len(rows), batch)]
    log(f"shard {shard}: {len(rows)} images")
    with ThreadPoolExecutor(workers) as pool:
        load = lambda c: [pool.submit(read, path(r)) for r in c]
        waiting = [load(c) for c in chunks[:4]]
        for k, chunk in enumerate(chunks):
            images = [f.result() for f in waiting.pop(0)]
            if k + 4 < len(chunks):
                waiting.append(load(chunks[k + 4]))
            grid, region, found, sizes = pipe(images)
            store["grid"][chunk] = quantize(grid, q["grid_mean"], q["grid_std"])
            for r, feat, (box, score, label), (h, w) in zip(chunk, region, found, sizes):
                n = len(box)
                scale = torch.tensor([w, h], device=box.device, dtype=torch.float32)
                centre, extent = (box[:, :2] + box[:, 2:]) / 2 / scale, (box[:, 2:] - box[:, :2]) / scale
                store["region"][r, :n] = quantize(feat, q["region_mean"], q["region_std"])
                store["box"][r, :n] = torch.cat([centre, extent], 1).cpu().numpy()
                store["label"][r, :n] = label.cpu().numpy()
                store["score"][r, :n] = score.cpu().numpy()
                store["count"][r] = n
            store["done"][chunk] = True
            seen += len(chunk)
            if k % 200 == 9 or k + 1 == len(chunks):
                rate = seen / (time.time() - began)
                log(f"shard {shard}: {seen}/{len(rows)} at {rate:.1f} images/s, {(len(rows) - seen) / rate / 60:.0f} min left")
            if deadline and time.time() > deadline:
                log(f"shard {shard}: stopping at the time limit")
                break
    for a in store.values():
        a.flush()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--detector", default="detector.pt")
    p.add_argument("--grid", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--region", default="google/siglip2-base-patch32-256")
    p.add_argument("--side", type=int, default=9)
    p.add_argument("--regions", type=int, default=30)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--stage", choices=("calibrate", "run"), required=True)
    p.add_argument("--deadline", type=float, default=0.0)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = Pipeline(vision(a.grid, device), vision(a.region, device), Detector(a.detector, device, keep=a.regions),
                    device, a.side, a.regions)
    if a.stage == "calibrate":
        meta = load_json(os.path.join(a.out, "meta.json"))
        n = len(meta["ids"])
        rng = np.random.default_rng(0)
        pick = np.sort(rng.permutation(meta["sizes"][0])[:1024])
        stats = calibrate(pipe, [os.path.join(meta["root"], meta["files"][r]) for r in pick])
        np.savez(os.path.join(a.out, "quant.npz"), **stats)
        arrays(a.out, n, a.regions, a.side, pipe.grid_dim(), pipe.region_dim(), "create")
        log("calibrated on", len(pick), "images; grid", a.side, "x", a.side, pipe.grid_dim(), "region", pipe.region_dim())
    else:
        run(pipe, a.out, a.shard, a.shards, a.batch, a.workers, a.deadline)


if __name__ == "__main__":
    main()
