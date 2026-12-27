import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from common import log, save_json
from data import Store
from evaluate import probes


def sentence_scores(logits, ids, mask):
    logp = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    return (logp * mask[:, 1:]).sum(1)


class Blip:
    prompt = "a picture of "

    def __init__(self, name, device, dtype):
        from transformers import BlipForConditionalGeneration, BlipProcessor
        self.tool = BlipProcessor.from_pretrained(name)
        self.tokenizer, self.vision = self.tool.tokenizer, self.tool.image_processor
        self.model = BlipForConditionalGeneration.from_pretrained(name).to(device, dtype).eval()

    def scores(self, pixels, ids, mask):
        ids = ids.clone()
        ids[:, 0] = self.model.config.text_config.bos_token_id
        seen = self.model.vision_model(pixel_values=pixels).last_hidden_state.repeat_interleave(2, 0)
        logits = self.model.text_decoder(input_ids=ids, attention_mask=mask, encoder_hidden_states=seen).logits
        return sentence_scores(logits, ids, mask)


class Git:
    prompt = ""

    def __init__(self, name, device, dtype):
        from transformers import AutoProcessor, GitForCausalLM
        self.tool = AutoProcessor.from_pretrained(name)
        self.tokenizer, self.vision = self.tool.tokenizer, self.tool.image_processor
        self.model = GitForCausalLM.from_pretrained(name).to(device, dtype).eval()

    def scores(self, pixels, ids, mask):
        logits = self.model(input_ids=ids, attention_mask=mask, pixel_values=pixels.repeat_interleave(2, 0)).logits
        return sentence_scores(logits[:, -ids.size(1):], ids, mask)


@torch.no_grad()
def choose(net, items, path, device, dtype, turn, batch=48, workers=8):
    margin = np.zeros(len(items))
    order = np.argsort([i[0] for i in items], kind="stable")

    def look(i):
        with Image.open(path(items[i][0])) as im:
            im = im.convert("RGB")
        return im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if turn else im

    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(items), batch):
            chunk = order[s:s + batch]
            pixels = net.vision(images=list(pool.map(look, chunk)), return_tensors="pt")["pixel_values"].to(device, dtype)
            text = [net.prompt + " ".join(items[i][k]) for i in chunk for k in (1, 2)]
            t = net.tokenizer(text, padding=True, return_tensors="pt").to(device)
            v = net.scores(pixels, t["input_ids"], t["attention_mask"]).view(-1, 2)
            margin[chunk] = (v[:, 0] - v[:, 1]).cpu().numpy()
    return margin


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--kind", choices=("blip", "git"), required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    net = (Blip if a.kind == "blip" else Git)(a.name, device, dtype)
    store = Store(a.data)
    path = lambda r: os.path.join(a.images, store.meta["files"][r])
    result, margins = {"name": a.name, "probe": {}}, {}
    for name, items in probes(store, "test").items():
        if not items:
            continue
        m = choose(net, items, path, device, dtype, False)
        entry = {"n": len(items), "accuracy": 100 * float((m > 0).mean())}
        margins[name] = [[int(i[0]) for i in items], [round(float(x), 4) for x in m]]
        if "horizontal" in name:
            r = choose(net, items, path, device, dtype, True)
            entry["flipped"] = 100 * float(((m > 0) != (r > 0)).mean())
            margins[name].append([round(float(x), 4) for x in r])
        result["probe"][name] = entry
        log(a.name, name, {k: round(v, 1) for k, v in entry.items()})
    save_json(a.out, result)
    save_json(a.out.replace(".json", "_items.json"), {"margins": margins})


if __name__ == "__main__":
    main()
