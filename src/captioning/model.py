import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BOS, EOS, PAD, UNK

GEOMETRY = ("none", "unsigned", "discrete", "signed")


def displacement(box):
    x, y, w, h = box.float().unbind(-1)
    w, h = w.clamp(min=1e-3), h.clamp(min=1e-3)
    dx = (x[:, None, :] - x[:, :, None]) / w[:, :, None]
    dy = (y[:, None, :] - y[:, :, None]) / h[:, :, None]
    dw = (w[:, None, :] / w[:, :, None]).log()
    dh = (h[:, None, :] / h[:, :, None]).log()
    return dx, dy, dw, dh


def relation(box, mode):
    dx, dy, dw, dh = displacement(box)
    if mode == "unsigned":
        dx, dy = dx.abs().clamp(min=1e-3).log(), dy.abs().clamp(min=1e-3).log()
    else:
        dx, dy = torch.asinh(dx * 10), torch.asinh(dy * 10)
    return torch.stack([dx, dy, dw, dh], -1)


def sector(box):
    x, y = box.float()[..., 0], box.float()[..., 1]
    dx, dy = x[:, None, :] - x[:, :, None], y[:, None, :] - y[:, :, None]
    s = torch.floor((torch.atan2(dy, dx) + math.pi / 8) / (math.pi / 4)).long() % 8
    return torch.where((dx.abs() < 1e-6) & (dy.abs() < 1e-6), torch.full_like(s, 8), s)


def sinusoid(v, dim=64, wave=1000.0, scale=100.0):
    k = dim // 8
    freq = scale / wave ** (torch.arange(k, device=v.device, dtype=torch.float32) / k)
    a = v[..., None] * freq
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.p = drop

    def split(self, x):
        return x.view(x.size(0), x.size(1), self.h, -1).transpose(1, 2)

    def join(self, x):
        return self.o(x.transpose(1, 2).flatten(2))

    def attend(self, q, k, v, mask=None, causal=False):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                              dropout_p=self.p if self.training else 0.0)

    def keys(self, x):
        return self.split(self.k(x)), self.split(self.v(x))


def feed(d, drop):
    return nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, drop, geometry, readout):
        super().__init__()
        self.attn = Attention(d, heads, drop)
        self.read = nn.Linear(heads * (64 + (16 if geometry == "discrete" else 0)), d, bias=False) if readout and geometry != "none" else None
        self.ff = feed(d, drop)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.geo = nn.Linear(64, heads) if geometry != "none" else None
        self.side = nn.Embedding(9, heads) if geometry == "discrete" else None
        self.sign = nn.Embedding(9, 16) if geometry == "discrete" and readout else None

    def forward(self, x, mask, geo, side):
        if self.geo is not None:
            w = F.relu(self.geo(geo)).float().clamp(min=1e-6).log().permute(0, 3, 1, 2)
            if self.side is not None:
                w = w + self.side(side).float().permute(0, 3, 1, 2)
            mask = mask + w
        h = self.n1(x)
        q = self.attn.split(self.attn.q(h))
        k, v = self.attn.keys(h)
        if self.read is None:
            y = self.attn.join(self.attn.attend(q, k, v, mask.to(q.dtype)))
        else:
            a = (q @ k.transpose(-1, -2) / math.sqrt(q.size(-1)) + mask).float().softmax(-1)
            a = F.dropout(a, self.attn.p, self.training).to(q.dtype)
            g = geo if self.sign is None else torch.cat([geo, self.sign(side)], -1)
            y = self.attn.join(a @ v) + self.read((a.transpose(1, 2) @ g.to(a.dtype)).flatten(2))
        x = x + self.drop(y)
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.self_attn, self.cross = Attention(d, heads, drop), Attention(d, heads, drop)
        self.ff = feed(d, drop)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def look(self, x, kv, mask):
        b, (n, t, d) = kv[0].size(0), x.shape
        q = self.cross.split(self.cross.q(self.n2(x)).reshape(b, -1, d))
        out = self.cross.join(self.cross.attend(q, kv[0], kv[1], mask))
        return out.reshape(n, t, d)

    def forward(self, x, kv, mask):
        h = self.n1(x)
        q = self.self_attn.split(self.self_attn.q(h))
        k, v = self.self_attn.keys(h)
        x = x + self.drop(self.self_attn.join(self.self_attn.attend(q, k, v, causal=True)))
        x = x + self.drop(self.look(x, kv, mask))
        return x + self.drop(self.ff(self.n3(x)))

    def step(self, x, t, kv, mask, cache):
        h = self.n1(x)
        q = self.self_attn.split(self.self_attn.q(h))
        k, v = self.self_attn.keys(h)
        cache[0][:, :, t:t + 1], cache[1][:, :, t:t + 1] = k, v
        x = x + self.self_attn.join(self.self_attn.attend(q, cache[0][:, :, :t + 1], cache[1][:, :, :t + 1]))
        x = x + self.look(x, kv, mask)
        return x + self.ff(self.n3(x))


class Captioner(nn.Module):
    def __init__(self, vocab, grid_dim, region_dim, d=512, heads=8, layers=3, drop=0.1,
                 geometry="signed", tokens="both", max_len=20, readout=True):
        super().__init__()
        if geometry not in GEOMETRY or tokens not in ("both", "region", "grid"):
            raise ValueError((geometry, tokens))
        self.geometry, self.tokens, self.max_len, self.d, self.heads = geometry, tokens, max_len, d, heads
        if tokens != "region":
            self.from_grid = nn.Sequential(nn.Linear(grid_dim, d), nn.LayerNorm(d), nn.Dropout(drop))
        if tokens != "grid":
            self.from_region = nn.Sequential(nn.Linear(region_dim, d), nn.LayerNorm(d), nn.Dropout(drop))
        self.kind = nn.Embedding(2, d)
        self.encoder = nn.ModuleList([EncoderLayer(d, heads, drop, geometry, readout) for _ in range(layers)])
        self.enc_norm = nn.LayerNorm(d)
        self.embed = nn.Embedding(vocab, d, padding_idx=PAD)
        pos = torch.arange(max_len + 2)[:, None].float()
        div = torch.exp(torch.arange(0, d, 2).float() * -math.log(10000.0) / d)
        table = torch.zeros(max_len + 2, d)
        table[:, 0::2], table[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("position", table, persistent=False)
        self.in_drop = nn.Dropout(drop)
        self.decoder = nn.ModuleList([DecoderLayer(d, heads, drop) for _ in range(layers)])
        self.dec_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, std=d ** -0.5)
        nn.init.normal_(self.kind.weight, std=0.02)
        for layer in self.encoder:
            if layer.geo is not None:
                nn.init.constant_(layer.geo.bias, 1.0)
                nn.init.normal_(layer.geo.weight, std=0.02)
            if layer.side is not None:
                nn.init.normal_(layer.side.weight, std=0.02)

    def encode(self, feats):
        parts, boxes, valid = [], [], []
        if self.tokens != "grid":
            r = feats["region"]
            parts.append(self.from_region(r) + self.kind.weight[0])
            boxes.append(feats["box"])
            valid.append(torch.arange(r.size(1), device=r.device)[None] < feats["count"][:, None])
        if self.tokens != "region":
            g = feats["grid"]
            parts.append(self.from_grid(g) + self.kind.weight[1])
            boxes.append(feats["cell"])
            valid.append(torch.ones(g.shape[:2], dtype=torch.bool, device=g.device))
        x, box, valid = torch.cat(parts, 1), torch.cat(boxes, 1), torch.cat(valid, 1)
        geo = side = None
        if self.geometry != "none":
            geo = sinusoid(relation(box, "signed" if self.geometry == "signed" else "unsigned"))
        if self.geometry == "discrete":
            side = sector(box)
        mask = torch.zeros(valid.size(0), 1, 1, valid.size(1), device=x.device)
        mask = mask.masked_fill(~valid[:, None, None], float("-inf"))
        for layer in self.encoder:
            x = layer(x, mask, geo, side)
        x = self.enc_norm(x)
        return [layer.cross.keys(x) for layer in self.decoder], valid[:, None, None]

    def decode(self, ids, memory, keep=None):
        kv, mask = memory
        x = self.in_drop(self.embed(ids) * math.sqrt(self.d) + self.position[:ids.size(1)])
        for layer, m in zip(self.decoder, kv):
            x = layer(x, m, mask)
        if keep is not None:
            x = x.flatten(0, 1)[keep]
        return self.out(self.dec_norm(x))

    def forward(self, feats, ids):
        return self.decode(ids, self.encode(feats))

    def new_cache(self, n, memory):
        k = memory[0][0][0]
        shape = (n, self.heads, self.max_len + 1, self.d // self.heads)
        return [[torch.zeros(shape, device=k.device, dtype=k.dtype) for _ in range(2)] for _ in self.decoder]

    def next_logp(self, token, t, memory, cache):
        kv, mask = memory
        x = self.embed(token[:, None]) * math.sqrt(self.d) + self.position[t]
        x = x.to(kv[0][0].dtype)
        for layer, m, c in zip(self.decoder, kv, cache):
            x = layer.step(x, t, m, mask, c)
        logits = self.out(self.dec_norm(x))[:, 0].float()
        logits[:, [PAD, BOS, UNK]] = float("-inf")
        return logits.log_softmax(-1)

    @torch.no_grad()
    def sample(self, memory, k):
        n = memory[0][0][0].size(0) * k
        device = memory[1].device
        cache = self.new_cache(n, memory)
        ids = torch.full((n, self.max_len + 2), PAD, device=device)
        ids[:, 0] = BOS
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for t in range(self.max_len + 1):
            logp = self.next_logp(ids[:, t], t, memory, cache)
            token = torch.multinomial(logp.exp(), 1)[:, 0].masked_fill(done, PAD)
            ids[:, t + 1] = token
            done |= token == EOS
            if t % 4 == 3 and done.all():
                break
        return ids[:, :t + 2]

    def beam(self, memory, size):
        return search([self], [memory], size)


@torch.no_grad()
def search(models, memories, size):
    first = models[0]
    n, max_len = memories[0][0][0][0].size(0), first.max_len
    device = memories[0][1].device
    caches = [m.new_cache(n * size, x) for m, x in zip(models, memories)]
    ids = torch.full((n * size, max_len + 2), PAD, device=device)
    ids[:, 0] = BOS
    score = torch.full((n, size), float("-inf"), device=device)
    score[:, 0] = 0
    done = torch.zeros(n, size, dtype=torch.bool, device=device)
    length = torch.zeros(n, size, device=device)
    base = torch.arange(n, device=device)[:, None] * size
    for t in range(max_len + 1):
        each = [m.next_logp(ids[:, t], t, x, c) for m, x, c in zip(models, memories, caches)]
        logp = each[0] if len(each) == 1 else torch.stack(each).logsumexp(0) - math.log(len(each))
        logp = logp.view(n, size, -1)
        v = logp.size(-1)
        stay = torch.full((v,), float("-inf"), device=device)
        stay[PAD] = 0
        total = score[..., None] + torch.where(done[..., None], stay, logp)
        grown = length + (~done).float()
        pick = (total / grown[..., None].clamp(min=1)).view(n, -1).topk(size, -1).indices
        score = total.view(n, -1).gather(1, pick)
        parent, token = pick // v, pick % v
        length = grown.gather(1, parent)
        done = done.gather(1, parent) | (token == EOS)
        order = (base + parent).view(-1)
        ids = ids[order]
        ids[:, t + 1] = token.view(-1)
        for cache in caches:
            for c in cache:
                for j in range(2):
                    c[j][:, :, :t + 1] = c[j][order, :, :t + 1]
        if t % 4 == 3 and done.all():
            break
    best = (score / length.clamp(min=1)).argmax(-1)
    return ids.view(n, size, -1)[torch.arange(n, device=device), best]
