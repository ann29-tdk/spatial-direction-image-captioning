import math
import re
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "captioning"), str(ROOT / "src" / "reporting")]

import make_all
import rows
from data import reflect
from model import Captioner
from train import contrast


def layout(images=3, regions=12, side=5, width=24):
    g = torch.Generator().manual_seed(0)
    box = torch.cat([torch.rand(images, regions, 2, generator=g) * 0.8 + 0.1, torch.rand(images, regions, 2, generator=g) * 0.3 + 0.05], -1)
    line = (torch.arange(side) + 0.5) / side
    y, x = torch.meshgrid(line, line, indexing="ij")
    cell = torch.stack([x, y, torch.full_like(x, 1 / side), torch.full_like(x, 1 / side)], -1).reshape(1, -1, 4).repeat(images, 1, 1)
    return {"region": torch.randn(images, regions, width, generator=g), "box": box, "count": torch.tensor([regions, regions - 3, regions - 5]),
            "grid": torch.randn(images, side * side, width, generator=g), "cell": cell}


def change(model, feats, axis):
    n = len(feats["box"])
    here = model.encode(feats)[0]
    there = model.encode(reflect(feats, torch.arange(n), torch.full((n,), axis)))[0]
    keep = torch.arange(feats["box"].size(1))[None] < feats["count"][:, None] if model.tokens == "region" else None
    return max(float(((a - b).abs().amax((1, 3)) * (1 if keep is None else keep)).max()) for p, q in zip(here, there) for a, b in zip(p, q))


@torch.no_grad()
def reflections():
    feats = layout()
    for tokens in ("region", "both"):
        for geometry in ("none", "unsigned", "discrete", "signed"):
            for readout in (False, True):
                torch.manual_seed(1)
                model = Captioner(50, 24, 24, d=64, heads=4, layers=2, geometry=geometry, tokens=tokens, readout=readout).eval()
                moved = [change(model, feats, axis) for axis in (0, 1)]
                same = geometry in ("none", "unsigned")
                assert (max(moved) < 1e-4) if same else (min(moved) > 1e-4), (tokens, geometry, readout, moved)
                print("ok", tokens, geometry, "readout" if readout else "gate only", "unchanged" if same else "changed", "by a reflection")


@torch.no_grad()
def bound():
    feats = layout()
    ids = torch.randint(5, 50, (8, 2, 9), generator=torch.Generator().manual_seed(2))
    item = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2]), ids, torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    for geometry in ("none", "unsigned"):
        torch.manual_seed(1)
        model = Captioner(50, 24, 24, d=64, heads=4, layers=2, geometry=geometry, tokens="region").eval()
        loss = float(contrast(model, feats, model.encode(feats), item, torch.device("cpu"), 1)[0])
        assert loss >= 2 * math.log(2) - 1e-5, loss
        print("ok", geometry, f"layout contrast {loss:.4f} is not below 2 log 2 = {2 * math.log(2):.4f}")


def outputs():
    for path in sorted((ROOT / "outputs").glob("*.txt")):
        tags = sorted(set(re.findall(r"^([A-Z]+) check ", path.read_text(), re.M)))
        for tag in tags:
            print("ok", path.name, tag, len(rows.blocks(str(path), tag)), "lines match their check sum")


def tables():
    with tempfile.TemporaryDirectory() as folder:
        make_all.tables(Path(folder))
        for path in sorted(Path(folder).glob("*.tex")):
            assert path.read_text() == (ROOT / "results" / "tables" / "tex" / path.name).read_text(), path.name
            print("ok", path.name, "is made again from the outputs")


if __name__ == "__main__":
    reflections()
    bound()
    outputs()
    tables()
    print("all checks passed")
