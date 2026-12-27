import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = [
    ("The cost of a wrong direction", "metric_study", "table01_metric_study",
     "Scores of 1,369 human captions from the Karpathy test split, as written and after one edit. Synonym keeps the direction, Reversed states the opposite one and Object replaces a noun. The direction cost holds the frequency and the length of the phrase fixed and has a 95% bootstrap interval over images. No loss is the share of reversed captions that lose nothing.",
     "notebooks/2_metric_study.ipynb", "outputs/2_metric_study.txt, results/raw/metric_study.json, results/raw/metric_spice_parts.json"),
    ("The compared encoders", None, "table02_encoders",
     "All encoders score attention between regions by content. The gate multiplies these scores by a function of the box pair, and the readout adds the attended geometry to the output. A reflection-invariant encoder gives the same output for a layout and its mirror image.",
     "src/captioning/model.py", "none"),
    ("The layout and its reflection", "fig1_layout", None,
     "Fig. 1. A scene, its boxes and the two numbers that the Object Relation Transformer (ORT) and the signed encoder read from a pair of boxes, before and after a reflection.",
     "src/reporting/figure_layout.py", "none"),
    ("The weight of the contrast", None, "table03_contrast_weight",
     "Trial runs for the weight of the counterfactual layout contrast (CLC) on the validation split: signed encoder, regions only, 28,000 training images, 12 epochs, one seed. Boxes is the mean accuracy over four tests with statements about box pairs, and Flips is the share of these statements for which the choice changed when the boxes were reflected.",
     "notebooks/1_features.ipynb, notebooks/3_studies.ipynb", "outputs/1_features.txt, outputs/3_studies_trials.txt"),
    ("Mechanism study", "fig2_mechanism", "table04_mechanism_study",
     "Region tokens only, cross-entropy training, Karpathy test split, mean and standard deviation over three seeds. Fig. 2 shows every trained model without CLC (circles) and with it (squares).",
     "notebooks/3_studies.ipynb, notebooks/4_analysis.ipynb", "outputs/4_analysis_models.txt"),
    ("Photographs from outside COCO", "fig3_examples", "table05_whatsup_photographs",
     "What'sUp photographs of Kamath et al. (2023): share of photographs for which the model prefers the true caption to the one with the opposite preposition. A model that goes by the words alone gets 50%, and 0% in the last column. Fig. 3 shows the first set of photographs with the detected boxes and the probabilities of ORT and of the signed encoder with CLC.",
     "notebooks/5_whatsup.ipynb", "outputs/5_whatsup_a.txt, outputs/5_whatsup_b.txt"),
    ("What the captions say", None, "table06_generated_captions",
     "Left: generated captions that relate two COCO classes vertically and can be checked against the ground-truth boxes, and the share with the right direction. Right: captions written again after the boxes were turned upside down, and the share that then stated the opposite relation, the same relation or neither. ORT writes the same caption for both layouts.",
     "notebooks/4_analysis.ipynb, src/captioning/controls.py", "outputs/4_analysis_controls_mechanism.txt, outputs/4_analysis_controls_full.txt, outputs/4_analysis_controls_extra_seeds.txt"),
    ("Tests of direction in the full study", None, "table07_direction_tests",
     "The models with region and grid features and two pretrained captioners that were fine-tuned on COCO. Noun is the control in which a noun of the human caption is replaced and the direction is kept.",
     "notebooks/4_analysis.ipynb, notebooks/1_features.ipynb", "outputs/4_analysis_models.txt, outputs/4_analysis_controls_full.txt, outputs/4_analysis_controls_extra_seeds.txt, outputs/1_features.txt"),
    ("Caption quality in the full study", "fig4_reward", "table08_full_study",
     "Region and grid features, Karpathy test split, mean and standard deviation over seeds. Fig. 4 shows the tests of direction and CIDEr-D before and after self-critical training.",
     "notebooks/3_studies.ipynb, notebooks/4_analysis.ipynb", "outputs/4_analysis_models.txt, outputs/4_analysis_spice.txt"),
    ("Captions for turned boxes", None, "table09_turned_boxes",
     "Captions of the signed encoder with CLC after self-critical training (first seed) for the true layout and for the boxes turned upside down, with the same image content. The rows are the first ten test images whose caption relates two COCO classes vertically.",
     "src/captioning/controls.py", "the TURNED lines that notebooks/4_analysis.ipynb prints"),
    ("Comparison with published captioners", None, "table10_published_captioners",
     "Published single models on the Karpathy test split after training with CIDEr-D as the reward, as reported in the cited papers, and two models of this work (means over three seeds).",
     "src/reporting/tables.py", "data/references.bib, outputs/4_analysis_models.txt, outputs/4_analysis_spice.txt")]


def page():
    out = ["# Results", "", "Every table and figure of the paper, with the code that made it and the output that it was read from. Numbers after ± are standard deviations over seeds. The tables are stored as CSV files in `results/tables` and as LaTeX rows in `results/tables/tex`."]
    for title, figure, table, text, code, output in PARTS:
        number = f"Table {int(table[5:7])}" if table else ""
        out += ["", f"## {title}", ""]
        if figure and figure.startswith("fig"):
            out += [f"![{title}](../figures/{figure}.png)", ""]
        out += [(number + ". " if number else "") + text, "", f"Code: {', '.join(f'`{c}`' for c in code.split(', '))}. Output: {output if ' ' in output.split(', ')[0] or output == 'none' else ', '.join(f'`{o}`' for o in output.split(', '))}."]
        if table:
            with open(ROOT / "results" / "tables" / f"{table}.csv", encoding="utf-8") as f:
                head, *body = list(csv.reader(f))
            if head[-1] == "Source":
                for row in body:
                    row[-1] = f"[link]({row[-1]})" if row[-1] else ""
            out += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            out += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "docs" / "results.md").write_text(page(), encoding="utf-8")
