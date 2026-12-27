import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import BOS, PAD, UNK, load_json, log, save_json
from data import Batches, Contrast, Store, reflect
from model import GEOMETRY, Captioner, search
from reward import CiderD, strip


class Precision:
    def __init__(self, device):
        self.device = device
        self.on = device.type == "cuda"
        native = self.on and torch.cuda.get_device_capability(device)[0] >= 8
        self.dtype = torch.bfloat16 if native else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.on and not native)

    def __call__(self):
        return torch.autocast(self.device.type, dtype=self.dtype if self.on else torch.bfloat16, enabled=self.on)


class Average:
    def __init__(self, model, decay):
        self.decay, self.steps = decay, 0
        self.state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        now = model.state_dict()
        torch._foreach_lerp_([self.state[k] for k in self.state], [now[k].float() for k in self.state], 1 - d)


def shorten(ids):
    ids = ids[:, :int((ids != PAD).sum(1).max())]
    return ids, torch.nonzero(ids[:, 1:].flatten()).flatten()


def tokens_logp(model, ids, keep, memory, banned=None):
    logits = model.decode(ids[:, :-1], memory, keep).float()
    if banned is not None:
        logits[:, banned] = float("-inf")
    return -F.cross_entropy(logits, ids[:, 1:].flatten()[keep], reduction="none")


def per_sentence(value, keep, ids):
    return torch.zeros(len(ids), device=value.device, dtype=value.dtype).index_add(0, keep // (ids.size(1) - 1), value)


def loglik(model, ids, memory):
    where = memory[1].device
    ids, keep = shorten(ids)
    ids, keep = ids.to(where, non_blocking=True), keep.to(where, non_blocking=True)
    return per_sentence(tokens_logp(model, ids, keep, memory), keep, ids)


def contrast(model, feats, memory, item, device, mirror):
    where, ids, axis = item
    where, ids = where.to(device, non_blocking=True), ids.flatten(0, 1)
    kv, valid = [tuple(x[where] for x in pair) for pair in memory[0]], memory[1][where]
    if mirror:
        there = model.encode(reflect(feats, where, axis.to(device, non_blocking=True)))
        kv = [tuple(torch.cat(x) for x in zip(*pairs)) for pairs in zip(kv, there[0])]
        valid, ids = torch.cat([valid, there[1]]), ids.repeat(2, 1)
    value = loglik(model, ids, (kv, valid)).view(1 + mirror, -1, 2)
    m = value[..., 0] - value[..., 1]
    right, first = (m[0] > 0).float().mean(), F.softplus(-m[0]).mean()
    if not mirror:
        return 2 * first, right, torch.zeros_like(right)
    return first + F.softplus(m[1]).mean(), right, (m[1] < 0).float().mean()


def caption_loss(model, ids, memory, smoothing, device):
    ids, real = shorten(ids)
    target = ids[:, 1:].flatten()[real].to(device, non_blocking=True)
    logits = model.decode(ids[:, :-1].to(device, non_blocking=True), memory, real.to(device, non_blocking=True))
    return F.cross_entropy(logits.float(), target, label_smoothing=smoothing)


def captions(models, store, rows, device, precision, beam, batch=100):
    models = models if isinstance(models, list) else [models]
    for m in models:
        m.eval()
    out = np.zeros((len(rows), store.max_len + 2), np.int64)
    done = 0
    for _, raw in Batches(store, rows, batch, models[0].tokens, False):
        with torch.no_grad(), precision():
            feats = store.ready(raw, device)
            ids = search(models, [m.encode(feats) for m in models], beam)
        out[done:done + len(ids)] = ids.cpu().numpy()
        done += len(ids)
    return out


def make_scorer(store, rows, device, limit, eos):
    caps, owner = [], []
    for j in range(0, len(rows), 4096):
        block = store.refs(rows[j:j + 4096], 7, limit, eos)
        keep = block.any(-1)
        caps.append(block[keep])
        owner.append(np.nonzero(keep)[0] + j)
    base = len(store.vocab.words) + 1
    return CiderD(torch.from_numpy(np.concatenate(caps)), torch.from_numpy(np.concatenate(owner)), base, device)


def validate(model, store, rows, scorer, refs, device, precision, beam):
    ids = torch.from_numpy(captions(model, store, rows, device, precision, beam))
    hyps = strip(ids, False)
    total = [scorer.score(hyps[s:s + 500, None].to(device), refs[s:s + 500].to(device)).flatten().cpu()
             for s in range(0, len(hyps), 500)]
    return 100 * torch.cat(total).mean().item(), (hyps != PAD).sum(1).float().mean().item()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=("xe", "rl"), required=True)
    p.add_argument("--init")
    p.add_argument("--geometry", choices=GEOMETRY, default="signed")
    p.add_argument("--tokens", choices=("both", "region", "grid"), default="both")
    p.add_argument("--contrast", type=float, default=0.0)
    p.add_argument("--contrast-from", type=int, default=1)
    p.add_argument("--readout", type=int, choices=(0, 1), default=1)
    p.add_argument("--mirror", type=int, choices=(0, 1), default=1)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--sharpen", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--beam", type=int, default=3)
    p.add_argument("--train-images", type=int, default=0)
    p.add_argument("--check-every", type=int, default=1)
    p.add_argument("--max-len", type=int, default=20)
    p.add_argument("--deadline", type=float, default=0.0)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    final = os.path.join(a.out, "done.json")
    if os.path.exists(final):
        log("already finished", a.out)
        return 0
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    precision = Precision(device)
    store = Store(a.data, a.max_len)
    rows = store.rows["train"]
    if a.train_images:
        rows = np.sort(np.random.default_rng(0).permutation(rows)[:a.train_images])
    start = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if a.stage == "rl" and start is None:
        p.error("--stage rl needs --init")
    config = start["config"] if start else dict(
        vocab=store.vocab.model_size, grid_dim=store.grid_dim, region_dim=store.region_dim, d=a.dim,
        layers=a.layers, drop=a.drop, geometry=a.geometry, tokens=a.tokens, max_len=a.max_len, readout=bool(a.readout))
    model = Captioner(**config).to(device)
    if start:
        model.load_state_dict({k: v.float() for k, v in start["model"].items()})
        with torch.no_grad():
            for q in model.out.parameters():
                q.mul_(a.sharpen)
    count = sum(q.numel() for q in model.parameters())
    average, shadow = Average(model, a.ema), Captioner(**config).to(device)
    lr = a.lr or (4e-4 if a.stage == "xe" else 2e-5)
    groups = [{"params": [q for q in model.parameters() if q.dim() > 1], "weight_decay": 0.02 if a.stage == "xe" else 0.0},
              {"params": [q for q in model.parameters() if q.dim() <= 1], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98))
    steps = len(rows) // a.batch
    total = steps * a.epochs
    warm = min(a.warmup, max(1, total // 10)) if a.stage == "xe" else 1
    low = 0.03

    def rate(s):
        if s < warm:
            return (s + 1) / warm
        return low + (1 - low) * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    val = store.rows["val"]
    val_scorer = make_scorer(store, val, device, 50, 0)
    val_refs = torch.from_numpy(store.refs(val, 7, 50, 0))
    scorer = make_scorer(store, rows, device, 25, 1) if a.stage == "rl" else None
    pairs = Contrast(store, rows, a.seed) if a.contrast > 0 else None
    history, best, first = [], -1.0, 1
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        average.state = {k: v.to(device) for k, v in s["average"].items()}
        average.steps = s["average_steps"]
        opt.load_state_dict(s["opt"])
        schedule.load_state_dict(s["schedule"])
        precision.scaler.load_state_dict(s["scaler"])
        history, best, first = s["history"], s["best"], s["epoch"] + 1
        log("resumed after epoch", s["epoch"])
    log(a.out, "geometry", config["geometry"], "tokens", config["tokens"], "contrast", a.contrast, "seed", a.seed,
        "parameters", count, "images", len(rows), "steps per epoch", steps)

    def keep(name, entry):
        path = os.path.join(a.out, name)
        torch.save({"model": {k: v.half().cpu() for k, v in average.state.items()}, "config": config,
                    "args": vars(a), "val_cider": entry["val_cider"], "epoch": entry["epoch"]}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def record(entry):
        nonlocal best
        history.append(entry)
        log(a.out, {k: round(v, 4) if isinstance(v, float) else v for k, v in entry.items()})
        if entry["val_cider"] > best:
            best = entry["val_cider"]
            keep("best.pt", entry)
        save_json(os.path.join(a.out, "log.json"), {"args": vars(a), "config": config, "parameters": count, "history": history})

    def check():
        shadow.load_state_dict(average.state)
        return validate(shadow, store, val, val_scorer, val_refs, device, precision, a.beam)

    if a.stage == "rl" and first == 1:
        c, l = check()
        record({"epoch": 0, "val_cider": c, "length": l})
    took = 0.0
    for epoch in range(first, a.epochs + 1):
        if a.deadline and time.time() + 1.15 * took + 60 > a.deadline:
            log(a.out, "pausing before epoch", epoch, "at the time limit")
            return 3
        began = time.time()
        rng = np.random.default_rng((a.seed, epoch, a.stage == "rl"))
        torch.manual_seed(a.seed * 1000 + epoch)
        opposed = pairs is not None and epoch >= a.contrast_from
        if opposed:
            pairs.rng = np.random.default_rng((a.seed, epoch, 7))
        sums, seen = torch.zeros(4, dtype=torch.float64, device=device), 0
        for batch, raw in Batches(store, rows, a.batch, config["tokens"], True, rng, True):
            feats = store.ready(raw, device)
            if a.stage == "xe":
                n = store.start[batch + 1] - store.start[batch]
                pick = np.argsort(rng.random((len(batch), 7)) + 10 * (np.arange(7)[None] >= n[:, None]), 1)[:, :5]
                pick = store.start[batch][:, None] + pick % n[:, None]
                model.train()
                with precision():
                    memory = model.encode(feats)
                    loss = caption_loss(model, torch.from_numpy(store.enc[pick.ravel()]), memory, a.smoothing, device)
                value = [loss.detach()]
            else:
                model.train()
                with precision():
                    memory = model.encode(feats)
                model.eval()
                with torch.no_grad(), precision():
                    ids = model.sample(([(k.detach(), v.detach()) for k, v in memory[0]], memory[1]), a.samples)
                refs = torch.from_numpy(store.refs(batch, 5, 25, 1)).to(device, non_blocking=True)
                reward = scorer.score(strip(ids, True).view(len(batch), a.samples, -1), refs)
                advantage = reward - (reward.sum(1, keepdim=True) - reward) / (a.samples - 1)
                model.train()
                with precision():
                    ids, real = shorten(ids)
                    logp = tokens_logp(model, ids, real, memory, [PAD, BOS, UNK])
                    loss = -(per_sentence(logp, real, ids) * advantage.flatten()).mean()
                value = [100 * reward.mean()]
            if opposed:
                item = pairs.sample(batch)
                if item:
                    with precision():
                        extra, right, flipped = contrast(model, feats, memory, item, device, a.mirror)
                    loss = loss + a.contrast * extra
                    value += [extra.detach(), right, flipped]
            opt.zero_grad(set_to_none=True)
            precision.scaler.scale(loss).backward()
            precision.scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            precision.scaler.step(opt)
            precision.scaler.update()
            schedule.step()
            average.update(model)
            sums[:len(value)] += torch.stack(value)
            seen += 1
            if seen % 100 == 0 and not torch.isfinite(sums).all():
                raise RuntimeError(f"the loss is not finite at epoch {epoch}, step {seen}")
            if seen % 500 == 0:
                log(a.out, f"epoch {epoch} step {seen}/{steps} value {sums[0].item() / seen:.3f} {(time.time() - began) / seen * 1000:.0f} ms/step")
        c, l = check() if epoch % a.check_every == 0 or epoch == a.epochs else (-1.0, 0.0)
        took = time.time() - began
        sums = sums.tolist()
        entry = {"epoch": epoch, ("loss" if a.stage == "xe" else "reward"): sums[0] / max(1, seen), "val_cider": c,
                 "length": l, "minutes": took / 60}
        if opposed:
            entry.update(contrast=sums[1] / max(1, seen), margin_right=sums[2] / max(1, seen), mirror_right=sums[3] / max(1, seen))
        record(entry)
        torch.save({"model": model.state_dict(), "average": average.state, "average_steps": average.steps,
                    "opt": opt.state_dict(), "schedule": schedule.state_dict(), "scaler": precision.scaler.state_dict(),
                    "history": history, "best": best, "epoch": epoch}, last + ".tmp")
        os.replace(last + ".tmp", last)
    keep("final.pt", history[-1])
    save_json(final, {"best": best, "epochs": a.epochs, "minutes": sum(h.get("minutes", 0) for h in history)})
    if os.path.exists(last):
        os.remove(last)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
