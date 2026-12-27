import math

import torch

from common import EOS, PAD


class CiderD:
    def __init__(self, caps, cap_image, base, device, n=4, sigma=6.0, chunk=200000):
        if base ** n >= 2 ** 63:
            raise ValueError("vocabulary too large for exact n-gram ids")
        self.n, self.sigma, self.base, self.device = n, sigma, base, device
        images = int(cap_image.max()) + 1
        self.log_docs = math.log(len(torch.unique(cap_image)))
        self.keys, self.idf = [], []
        for k in range(1, n + 1):
            grams, owner = [], []
            for s in range(0, len(caps), chunk):
                g, valid = self.grams(caps[s:s + chunk].to(device).long(), k)
                grams.append(g[valid].cpu())
                owner.append(cap_image[s:s + chunk].to(device)[:, None].expand_as(g)[valid].cpu())
            keys, inverse = torch.unique(torch.cat(grams), return_inverse=True)
            pair = torch.unique(torch.cat(owner).long() * len(keys) + inverse)
            df = torch.bincount(pair % len(keys), minlength=len(keys)).float()
            self.keys.append(keys.to(device))
            self.idf.append((self.log_docs - df.clamp(min=1).log()).to(device))
        self.images = images

    def grams(self, ids, k):
        g = ids.unfold(-1, k, 1)
        power = self.base ** torch.arange(k - 1, -1, -1, device=ids.device)
        return (g * power).sum(-1), (g != PAD).all(-1)

    def weight(self, g, k):
        keys, idf = self.keys[k - 1], self.idf[k - 1]
        at = torch.searchsorted(keys, g).clamp(max=len(keys) - 1)
        return torch.where(keys[at] == g, idf[at], torch.full_like(g, 0, dtype=torch.float32) + self.log_docs)

    def side(self, ids, k):
        g, valid = self.grams(ids, k)
        idf = self.weight(g, k)
        same = (g[..., :, None] == g[..., None, :]) & valid[..., None, :] & valid[..., :, None]
        tf = same.sum(-1).float()
        norm = (tf * idf * idf * valid).sum(-1).sqrt()
        return g, valid, idf, tf, norm

    @torch.no_grad()
    def score(self, hyps, refs):
        hyps, refs = hyps.long(), refs.long()
        present = (refs != PAD).any(-1)
        lh = (hyps != PAD).sum(-1).sub(1).clamp(min=0).float()
        lr = (refs != PAD).sum(-1).sub(1).clamp(min=0).float()
        penalty = torch.exp(-(lh[:, :, None] - lr[:, None, :]) ** 2 / (2 * self.sigma ** 2))
        total = torch.zeros_like(penalty)
        for k in range(1, self.n + 1):
            if hyps.size(-1) < k or refs.size(-1) < k:
                continue
            gh, vh, wh, th, nh = self.side(hyps, k)
            gr, vr, _, _, nr = self.side(refs, k)
            count = ((gh[:, :, None, :, None] == gr[:, None, :, None, :]) & vr[:, None, :, None, :]).sum(-1).float()
            tf = th[:, :, None, :]
            part = wh[:, :, None, :] ** 2 * torch.minimum(tf, count) * count / tf.clamp(min=1)
            dot = (part * vh[:, :, None, :]).sum(-1)
            denom = nh[:, :, None] * nr[:, None, :]
            total += torch.where(denom > 0, dot / denom.clamp(min=1e-12), dot)
        total = total * penalty / self.n
        return 10 * (total * present[:, None, :]).sum(-1) / present.sum(-1, keepdim=True).clamp(min=1)


def strip(ids, keep_eos):
    body = ids[:, 1:]
    return body if keep_eos else body.masked_fill(body == EOS, PAD)
