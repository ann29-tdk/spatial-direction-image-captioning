import argparse

from common import save_json

VARIANTS = {
    "none": ("none", 0, 0), "ort": ("unsigned", 0, 0), "unsigned": ("unsigned", 1, 0), "discrete": ("discrete", 1, 0),
    "gate": ("signed", 0, 0), "signed": ("signed", 1, 0),
    "none_c": ("none", 0, 1), "ort_c": ("unsigned", 0, 1), "unsigned_c": ("unsigned", 1, 1),
    "discrete_c": ("discrete", 1, 1), "gate_c": ("signed", 0, 1), "signed_c": ("signed", 1, 1), "signed_t": ("signed", 1, 1)}


def value(kind):
    return lambda s: s if s.startswith("@") else kind(s)


def runs(tag, variant, tokens, seed, a):
    g, r, c = VARIANTS[variant]
    n = f"{tag}_{variant}_s{seed}"
    w, m, start = a.weight if c else 0.0, int(not variant.endswith("_t")), a.contrast_from if c else 1
    out = [{"name": n, "kind": "xe", "args": {"geometry": g, "readout": r, "tokens": tokens, "contrast": w, "mirror": m, "contrast-from": start,
                                             "seed": seed, "epochs": a.xe_epochs, "train-images": a.train_images, "check-every": 4}},
           {"name": n + "_test", "kind": "eval", "of": [n]}]
    if a.rl_epochs:
        out += [{"name": n + "_rl", "kind": "rl", "init": n, "args": {"contrast": w, "mirror": m, "seed": seed, "epochs": a.rl_epochs, "check-every": 4,
                                                                     "lr": a.rl_lr, "sharpen": a.sharpen}},
                {"name": n + "_rl_test", "kind": "eval", "of": [n + "_rl"]}]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--tokens", choices=("both", "region", "grid"), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--xe-epochs", type=int, default=12)
    p.add_argument("--rl-epochs", type=int, default=0)
    p.add_argument("--rl-lr", type=value(float), default=2e-5)
    p.add_argument("--sharpen", type=value(float), default=1.0)
    p.add_argument("--weight", type=value(float), default=0.2)
    p.add_argument("--contrast-from", type=value(int), default=1)
    p.add_argument("--train-images", type=int, default=0)
    p.add_argument("--ensemble", action="store_true")
    a = p.parse_args()
    jobs = [j for s in a.seeds for v in a.variants for j in runs(a.tag, v, a.tokens, s, a)]
    if a.ensemble:
        end = "_rl" if a.rl_epochs else ""
        jobs += [{"name": f"{a.tag}_{v}_ensemble", "kind": "eval", "of": [f"{a.tag}_{v}_s{s}{end}" for s in a.seeds]}
                 for v in a.variants]
    save_json(a.out, jobs)
