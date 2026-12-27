import csv
import re
from pathlib import Path

import rows as R

ROOT = Path(__file__).resolve().parents[2]
OUT, RAW, TABLES = ROOT / "outputs", ROOT / "results" / "raw", ROOT / "results" / "tables"
SCORES = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D", "SPICE"]
STAGES = ["Cross-entropy", "Self-critical training", "Ensembles of three seeds", "Pretrained captioners"]
SPLIT = {"direction": STAGES, "full": STAGES,
         "published": ["Decoder trained on COCO, region features", "Decoder trained on COCO, later features", "This work", "Decoder pretrained on web data"]}
SHAPE = {
    "metric": ("table01_metric_study", ["Metric", "Original", "Synonym", "Reversed", "Object", "Direction cost (95% interval)", "Object cost", "No loss (%)"]),
    "variants": ("table02_encoders", ["Encoder", "Pair geometry", "Gate", "Readout", "Reflection-invariant"]),
    "pilot": ("table03_contrast_weight", ["Round", "Weight", "From epoch", "CIDEr-D", "METEOR", "Human captions (%)", "Boxes (%)", "Flips (%)"]),
    "mechanism": ("table04_mechanism_study", ["Encoder", "Seeds", "CIDEr-D", "METEOR", "Human captions (%)", "Boxes, CLC wording (%)", "Boxes, new wording (%)", "VSR (%)", "Flips (%)"]),
    "whatsup": ("table05_whatsup_photographs", ["Encoder", "Seeds", "Left or right, A (%)", "Left or right, B (%)", "On or under, A (%)", "Front or behind, B (%)", "Left or right, both photographs (%)"]),
    "captions": ("table06_generated_captions", ["Writer", "Contrast", "Captions, true layout", "Right (%)", "Captions, boxes upside down", "Opposite (%)", "Same (%)", "Neither (%)"]),
    "direction": ("table07_direction_tests", ["Model", "Captions, direction (%)", "Captions, noun (%)", "Vertical, CLC wording (%)", "Vertical, new wording (%)", "Horizontal, CLC wording (%)", "Horizontal, new wording (%)", "VSR (%)", "Flips (%)"]),
    "full": ("table08_full_study", ["Encoder", "Seeds", *SCORES]),
    "turned": ("table09_turned_boxes", ["True layout", "Boxes upside down"]),
    "published": ("table10_published_captioners", ["Model", "Visual features", *SCORES])}


def sources():
    out = {}
    for key, body in re.findall(r"@\w+\{(\w+),(.*?)\n(?=@|\Z)", (ROOT / "data" / "references.bib").read_text() + "\n", re.S):
        doi = re.search(r"doi = \{([^}]*)\}", body)
        note = re.search(r"arXiv:([\d.]+)", body)
        out[key] = "https://doi.org/" + doi[1] if doi else "https://arxiv.org/abs/" + note[1] if note else ""
    return out


def clean(cell):
    cell = re.sub(r"\\citep\{\w+\}", "", cell)
    while re.search(r"\\(ours|emph)\{", cell):
        cell = re.sub(r"\\(?:ours|emph)\{([^{}]*)\}", r"\1", cell)
    cell = cell.replace(r"$\,\pm\,$", " ± ").replace(r"\,", " ").replace("$", "").strip()
    return "" if cell == "--" else cell


def table(name):
    links, block, out = sources(), 0, []
    names, title = SPLIT.get(name), None
    for line in (TABLES / "tex" / f"{name}.tex").read_text().splitlines():
        line = line.strip()
        if line == r"\midrule":
            block += 1
        elif line.startswith(r"\multicolumn"):
            title = clean(re.search(r"\\emph\{[^}]*\}", line)[0])
        elif line:
            cells = [c.strip() for c in line.removesuffix(r"\\").split(" & ")]
            cite = re.search(r"\\citep\{(\w+)\}", cells[0])
            row = [clean(c) for c in cells]
            if names or title:
                row = [names[block] if names else title] + row
            if name == "published":
                row.append(links.get(cite[1], "") if cite else "")
            out.append(row)
    head = list(SHAPE[name][1])
    width = max(map(len, out))
    if names or title:
        head = ["Block"] + head
        out = [[""] + row if len(row) < width else row for row in out]
    if name == "published":
        head.append("Source")
    return head, out


def save(path, head, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([head, *body])


def models():
    head = ["model", "study", "encoder", "contrast", "seed", "self_critical", "ensemble", *SCORES]
    head += [f"right_{p}" for p in R.PROBES] + [f"flipped_{p}" for p in R.PROBES] + ["captions_with_vertical_direction", "captions_checked", "captions_right"]
    body = []
    for line, r in zip(R.read(OUT / "4_analysis_models.txt"), R.rows(OUT / "4_analysis_models.txt", spice=OUT / "4_analysis_spice.txt")):
        scores, right, flips, said = [part.split() for part in line.split(" | ")]
        assert scores[0] == r["name"]
        spice = r.get("SPICE")
        scores[6] = "" if spice is None or spice != spice else f"{spice:.3f}"
        body.append([r["name"], {"m": "mechanism", "f": "full"}[r["tag"]], r["variant"], "yes" if r["clc"] or r["variant"] == "signed_t" else "no",
                     r["seed"] or "", "yes" if r["rl"] or r["ensemble"] else "no", "yes" if r["ensemble"] else "no",
                     *scores[1:], *right, *flips, *["" if x == "-" else x for x in said]])
    return head, body


def differences():
    body = []
    files = [("4_analysis_models.txt", "TEST"), ("4_analysis_spice.txt", "STEST"), ("4_analysis_controls_mechanism.txt", "SDIFF"),
             ("4_analysis_controls_full.txt", "SDIFF"), ("4_analysis_controls_extra_seeds.txt", "SDIFF")]
    for file, tag in files:
        for line in R.blocks(OUT / file, tag):
            pair, *rest = line.split()
            measure = rest[0] if len(rest) == 4 else "generated captions with the right direction"
            body.append([*pair.split(":"), measure, *[x.lstrip("+") for x in rest[-3:]], file])
    for part in "ab":
        for line in R.blocks(OUT / f"5_whatsup_{part}.txt", "GAP"):
            pair, group, values = line.split(" | ")
            one, two = [re.sub(r"_s1((?:_rl)?_test) x3$", r"\1", x) for x in pair.split(" minus ")]
            body.append([one, two, "photographs, " + group, *values.split(), f"5_whatsup_{part}.txt"])
    seen, out = set(), []
    for row in body:
        if tuple(row[:6]) not in seen:
            seen.add(tuple(row[:6]))
            out.append(row)
    return ["model", "reference", "measure", "difference", "low", "high", "file"], out


def photographs():
    head, body = ["model", "group", "right", "flipped", "both_right"], []
    for r in R.whatsup(*[str(OUT / f"5_whatsup_{p}.txt") for p in "ab"]):
        for group in r["right"]:
            body.append([r["name"], group, r["right"][group], r["flips"][group], r["pairs"][group]])
    return head, body


def four():
    head, body = ["model", "subset", "right", "pairs", "sets_of_four", "right_minus_prior", "pairs_minus_prior", "sets_of_four_minus_prior"], []
    for part in "ab":
        for line in R.blocks(OUT / f"5_whatsup_{part}.txt", "FOUR"):
            name, plain, prior = line.split(" | ")
            body.append([name, part.upper(), *plain.split(), *prior.split()])
    return head, body


if __name__ == "__main__":
    for name, (file, _) in SHAPE.items():
        save(TABLES / f"{file}.csv", *table(name))
    save(RAW / "models.csv", *models())
    save(RAW / "differences.csv", *differences())
    save(RAW / "photographs.csv", *photographs())
    save(RAW / "photographs_four_captions.csv", *four())
