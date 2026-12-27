# Results

Every table and figure of the paper, with the code that made it and the output that it was read from. Numbers after ± are standard deviations over seeds. The tables are stored as CSV files in `results/tables` and as LaTeX rows in `results/tables/tex`.

## The cost of a wrong direction

Table 1. Scores of 1,369 human captions from the Karpathy test split, as written and after one edit. Synonym keeps the direction, Reversed states the opposite one and Object replaces a noun. The direction cost holds the frequency and the length of the phrase fixed and has a 95% bootstrap interval over images. No loss is the share of reversed captions that lose nothing.

Code: `notebooks/2_metric_study.ipynb`. Output: `outputs/2_metric_study.txt`, `results/raw/metric_study.json`, `results/raw/metric_spice_parts.json`.

| Metric | Original | Synonym | Reversed | Object | Direction cost (95% interval) | Object cost | No loss (%) |
|---|---|---|---|---|---|---|---|
| BLEU-4 | 20.59 | 15.80 | 15.38 | 15.04 |  | -5.55 |  |
| ROUGE-L | 49.42 | 46.04 | 45.70 | 42.78 | -0.22 (-0.31 to -0.14) | -6.65 | 53.4 |
| METEOR | 26.35 | 24.85 | 23.93 | 20.48 | -0.76 (-0.93 to -0.60) | -5.87 | 34.7 |
| CIDEr-D | 98.15 | 81.92 | 82.92 | 62.69 | -0.56 (-0.94 to -0.22) | -35.46 | 18.8 |
| SPICE | 22.41 | 21.75 | 21.55 | 13.93 | 0.00 (-0.08 to 0.09) | -8.49 | 79.4 |
| SPICE, relations | 3.58 | 2.98 | 2.80 | 1.15 | -0.05 (-0.15 to 0.05) | -2.43 | 96.1 |
| CLIP-S | 77.39 | 77.67 | 76.97 | 67.84 | -0.63 (-0.74 to -0.52) | -9.55 | 42.0 |
| RefCLIP-S | 81.87 | 82.01 | 81.37 | 71.76 | -0.61 (-0.70 to -0.52) | -10.11 | 39.4 |

## The compared encoders

Table 2. All encoders score attention between regions by content. The gate multiplies these scores by a function of the box pair, and the readout adds the attended geometry to the output. A reflection-invariant encoder gives the same output for a layout and its mirror image.

Code: `src/captioning/model.py`. Output: none.

| Encoder | Pair geometry | Gate | Readout | Reflection-invariant |
|---|---|---|---|---|
| None | no boxes | no | no | yes |
| Unsigned gate (ORT) | logarithms of absolute distances | yes | no | yes |
| Unsigned | logarithms of absolute distances | yes | yes | yes |
| Eight directions | logarithms of absolute distances and angle sector | yes | yes | no |
| Signed gate | signed displacements | yes | no | no |
| Signed | signed displacements | yes | yes | no |

## The layout and its reflection

![The layout and its reflection](../figures/fig1_layout.png)

Fig. 1. A scene, its boxes and the two numbers that the Object Relation Transformer (ORT) and the signed encoder read from a pair of boxes, before and after a reflection.

Code: `src/reporting/figure_layout.py`. Output: none.

## The weight of the contrast

Table 3. Trial runs for the weight of the counterfactual layout contrast (CLC) on the validation split: signed encoder, regions only, 28,000 training images, 12 epochs, one seed. Boxes is the mean accuracy over four tests with statements about box pairs, and Flips is the share of these statements for which the choice changed when the boxes were reflected.

Code: `notebooks/1_features.ipynb`, `notebooks/3_studies.ipynb`. Output: `outputs/1_features.txt`, `outputs/3_studies_trials.txt`.

| Round | Weight | From epoch | CIDEr-D | METEOR | Human captions (%) | Boxes (%) | Flips (%) |
|---|---|---|---|---|---|---|---|
| 1 | 0 |  | 112.2 | 28.1 | 92.6 | 57.2 | 6.3 |
| 1 | 0.1 | 1 | 110.7 | 27.9 | 92.0 | 85.5 | 83.2 |
| 1 | 0.3 | 1 | 101.5 | 26.5 | 92.1 | 83.7 | 86.9 |
| 1 | 1 | 1 | 71.6 | 21.9 | 90.8 | 58.8 | 49.0 |
| 2 | 0 |  | 112.0 | 28.1 | 92.6 | 57.1 | 6.3 |
| 2 | 0.01 | 1 | 111.6 | 28.1 | 87.2 | 76.0 | 69.8 |
| 2 | 0.03 | 1 | 112.3 | 28.2 | 90.7 | 81.8 | 79.6 |
| 2 | 0.03 | 7 | 112.8 | 28.3 | 83.8 | 75.7 | 68.0 |
| 2 | 0.1 | 7 | 112.4 | 28.2 | 85.9 | 80.6 | 77.5 |

## Mechanism study

![Mechanism study](../figures/fig2_mechanism.png)

Table 4. Region tokens only, cross-entropy training, Karpathy test split, mean and standard deviation over three seeds. Fig. 2 shows every trained model without CLC (circles) and with it (squares).

Code: `notebooks/3_studies.ipynb`, `notebooks/4_analysis.ipynb`. Output: `outputs/4_analysis_models.txt`.

| Block | Encoder | Seeds | CIDEr-D | METEOR | Human captions (%) | Boxes, CLC wording (%) | Boxes, new wording (%) | VSR (%) | Flips (%) |
|---|---|---|---|---|---|---|---|---|---|
| No contrast | None | 3 | 120.5 ± 0.6 | 29.4 ± 0.1 | 94.6 ± 0.3 | 55.3 ± 0.2 | 56.5 ± 0.5 | 59.8 ± 5.3 | 0.0 ± 0.0 |
| No contrast | Unsigned gate (ORT) | 3 | 120.8 ± 1.1 | 29.4 ± 0.1 | 94.6 ± 0.3 | 55.0 ± 1.1 | 54.4 ± 0.6 | 59.5 ± 4.4 | 0.0 ± 0.1 |
| No contrast | Unsigned | 3 | 122.4 ± 0.8 | 29.6 ± 0.0 | 94.9 ± 0.8 | 55.2 ± 1.2 | 56.8 ± 0.4 | 63.1 ± 2.5 | 0.1 ± 0.0 |
| No contrast | Eight directions | 3 | 122.4 ± 0.7 | 29.7 ± 0.1 | 95.3 ± 0.7 | 56.2 ± 1.7 | 56.4 ± 2.3 | 61.7 ± 1.3 | 6.8 ± 0.6 |
| No contrast | Signed gate | 3 | 120.7 ± 0.6 | 29.4 ± 0.1 | 94.8 ± 0.2 | 54.9 ± 1.1 | 55.5 ± 0.9 | 59.5 ± 7.6 | 1.0 ± 0.3 |
| No contrast | Signed | 3 | 122.7 ± 0.6 | 29.7 ± 0.0 | 95.0 ± 0.4 | 59.8 ± 1.6 | 58.1 ± 1.2 | 63.4 ± 3.1 | 9.5 ± 0.9 |
| Reversed captions only | Signed | 3 | 121.7 ± 0.6 | 29.5 ± 0.1 | 97.2 ± 0.4 | 90.9 ± 1.1 | 81.6 ± 4.2 | 69.4 ± 0.8 | 69.6 ± 5.8 |
| CLC | None | 3 | 121.6 ± 0.5 | 29.4 ± 0.1 | 62.2 ± 0.5 | 48.6 ± 0.7 | 52.4 ± 1.2 | 54.8 ± 7.1 | 0.0 ± 0.0 |
| CLC | Unsigned gate (ORT) | 3 | 122.1 ± 0.7 | 29.4 ± 0.0 | 60.7 ± 1.2 | 51.3 ± 1.4 | 52.1 ± 1.7 | 58.1 ± 7.9 | 0.2 ± 0.0 |
| CLC | Unsigned | 3 | 123.5 ± 0.3 | 29.6 ± 0.0 | 62.6 ± 1.6 | 49.0 ± 1.7 | 52.8 ± 0.4 | 55.9 ± 4.1 | 0.3 ± 0.3 |
| CLC | Eight directions | 3 | 122.1 ± 0.3 | 29.6 ± 0.1 | 92.3 ± 1.0 | 94.1 ± 1.8 | 82.8 ± 5.0 | 69.7 ± 2.1 | 85.1 ± 4.9 |
| CLC | Signed gate | 3 | 120.9 ± 0.8 | 29.3 ± 0.1 | 88.2 ± 1.3 | 65.6 ± 0.8 | 52.3 ± 1.2 | 60.3 ± 3.3 | 41.2 ± 1.0 |
| CLC | Signed | 3 | 122.4 ± 0.6 | 29.6 ± 0.1 | 92.1 ± 0.6 | 94.7 ± 0.8 | 86.3 ± 1.8 | 72.8 ± 1.4 | 89.4 ± 0.9 |

## Photographs from outside COCO

![Photographs from outside COCO](../figures/fig3_examples.png)

Table 5. What'sUp photographs of Kamath et al. (2023): share of photographs for which the model prefers the true caption to the one with the opposite preposition. A model that goes by the words alone gets 50%, and 0% in the last column. Fig. 3 shows the first set of photographs with the detected boxes and the probabilities of ORT and of the signed encoder with CLC.

Code: `notebooks/5_whatsup.ipynb`. Output: `outputs/5_whatsup_a.txt`, `outputs/5_whatsup_b.txt`.

| Block | Encoder | Seeds | Left or right, A (%) | Left or right, B (%) | On or under, A (%) | Front or behind, B (%) | Left or right, both photographs (%) |
|---|---|---|---|---|---|---|---|
| Regions only, cross-entropy | None | 3 | 49.2 ± 0.6 | 50.0 ± 0.0 | 51.0 ± 1.3 | 50.8 ± 0.8 | 0.2 ± 0.3 |
| Regions only, cross-entropy | ORT | 3 | 48.5 ± 1.0 | 50.5 ± 0.5 | 50.3 ± 0.6 | 51.3 ± 2.0 | 1.0 ± 0.8 |
| Regions only, cross-entropy | Signed | 3 | 51.0 ± 1.3 | 50.0 ± 0.5 | 52.0 ± 0.8 | 51.2 ± 0.6 | 1.7 ± 0.7 |
| Regions only, cross-entropy | Signed, reversed captions | 3 | 90.9 ± 1.5 | 99.5 ± 0.5 | 55.5 ± 4.4 | 57.7 ± 5.4 | 91.1 ± 1.7 |
| Regions only, cross-entropy | ORT + CLC | 1 | 50.5 | 52.5 | 60.7 | 51.0 | 4.9 |
| Regions only, cross-entropy | Eight directions + CLC | 3 | 95.6 ± 0.9 | 99.0 ± 0.0 | 65.7 ± 0.8 | 64.0 ± 4.9 | 95.5 ± 0.5 |
| Regions only, cross-entropy | Signed gate + CLC | 3 | 50.0 ± 0.5 | 50.7 ± 1.2 | 54.2 ± 2.7 | 50.8 ± 2.0 | 5.9 ± 2.6 |
| Regions only, cross-entropy | Signed + CLC | 3 | 95.1 ± 3.0 | 99.2 ± 0.3 | 63.4 ± 5.5 | 60.0 ± 4.5 | 95.0 ± 3.2 |
| Regions and grid, cross-entropy | None | 1 | 50.5 | 50.0 | 58.7 |  | 0.5 |
| Regions and grid, cross-entropy | ORT | 3 | 50.0 ± 0.0 | 50.0 ± 0.0 | 60.0 ± 2.9 |  | 0.0 ± 0.0 |
| Regions and grid, cross-entropy | ORT + CLC | 1 | 51.5 | 49.0 | 73.3 |  | 4.4 |
| Regions and grid, cross-entropy | Signed | 1 | 50.0 | 49.0 | 56.3 |  | 0.0 |
| Regions and grid, cross-entropy | Signed + CLC | 3 | 97.6 ± 0.5 | 99.5 ± 0.9 | 80.8 ± 5.8 |  | 97.6 ± 1.0 |
| Regions and grid, self-critical training | None | 1 | 47.6 | 48.0 | 54.9 |  | 5.3 |
| Regions and grid, self-critical training | ORT | 3 | 51.0 ± 0.9 | 49.2 ± 0.8 | 51.3 ± 2.9 |  | 4.4 ± 2.6 |
| Regions and grid, self-critical training | ORT + CLC | 1 | 47.1 | 48.0 | 51.0 |  | 1.0 |
| Regions and grid, self-critical training | Signed | 1 | 50.0 | 51.0 | 63.6 |  | 5.9 |
| Regions and grid, self-critical training | Signed + CLC | 3 | 96.9 ± 0.3 | 99.7 ± 0.6 | 78.1 ± 7.6 |  | 97.2 ± 1.0 |

## What the captions say

Table 6. Left: generated captions that relate two COCO classes vertically and can be checked against the ground-truth boxes, and the share with the right direction. Right: captions written again after the boxes were turned upside down, and the share that then stated the opposite relation, the same relation or neither. ORT writes the same caption for both layouts.

Code: `notebooks/4_analysis.ipynb`, `src/captioning/controls.py`. Output: `outputs/4_analysis_controls_mechanism.txt`, `outputs/4_analysis_controls_full.txt`, `outputs/4_analysis_controls_extra_seeds.txt`.

| Block | Writer | Contrast | Captions, true layout | Right (%) | Captions, boxes upside down | Opposite (%) | Same (%) | Neither (%) |
|---|---|---|---|---|---|---|---|---|
|  | Human captions |  | 219 | 86.3 |  |  |  |  |
| Regions, cross-entropy | ORT | none | 160 | 76.9 ± 1.7 |  |  |  |  |
| Regions, cross-entropy | Eight directions | none | 164 | 77.7 ± 1.3 | 268 | 0.0 ± 0.0 | 79.2 ± 2.5 | 20.8 ± 2.5 |
| Regions, cross-entropy | Signed | none | 159 | 76.5 ± 3.9 | 271 | 0.1 ± 0.2 | 75.0 ± 3.1 | 24.9 ± 3.1 |
| Regions, cross-entropy | Signed | reversed captions | 159 | 75.8 ± 3.8 | 264 | 0.1 ± 0.2 | 73.1 ± 5.0 | 26.8 ± 5.0 |
| Regions, cross-entropy | Eight directions | CLC | 161 | 78.9 ± 1.4 | 247 | 59.3 ± 3.1 | 0.7 ± 0.8 | 40.0 ± 3.2 |
| Regions, cross-entropy | Signed gate | CLC | 127 | 82.1 ± 1.7 | 213 | 38.9 ± 7.4 | 4.8 ± 1.7 | 56.3 ± 8.8 |
| Regions, cross-entropy | Signed | CLC | 151 | 81.7 ± 1.8 | 243 | 61.8 ± 2.1 | 0.4 ± 0.4 | 37.8 ± 1.9 |
| Regions and grid, cross-entropy | ORT | none | 138 | 77.7 ± 4.1 |  |  |  |  |
| Regions and grid, cross-entropy | ORT | CLC | 84 | 79.1 ± 1.9 |  |  |  |  |
| Regions and grid, cross-entropy | Signed | none | 150 | 79.0 ± 3.7 | 227 | 0.0 ± 0.0 | 88.5 ± 1.7 | 11.5 ± 1.7 |
| Regions and grid, cross-entropy | Signed | CLC | 159 | 79.4 ± 3.3 | 240 | 37.7 ± 16.2 | 4.3 ± 2.4 | 58.0 ± 13.8 |
| Regions and grid, self-critical training | ORT | none | 60 | 74.6 ± 4.4 |  |  |  |  |
| Regions and grid, self-critical training | ORT | CLC | 1 |  |  |  |  |  |
| Regions and grid, self-critical training | Signed | none | 66 | 76.1 ± 2.1 | 102 | 0.3 ± 0.5 | 87.3 ± 2.6 | 12.4 ± 2.2 |
| Regions and grid, self-critical training | Signed | CLC | 74 | 72.1 ± 1.4 | 110 | 37.4 ± 6.3 | 7.6 ± 3.1 | 54.9 ± 3.6 |

## Tests of direction in the full study

Table 7. The models with region and grid features and two pretrained captioners that were fine-tuned on COCO. Noun is the control in which a noun of the human caption is replaced and the direction is kept.

Code: `notebooks/4_analysis.ipynb`, `notebooks/1_features.ipynb`. Output: `outputs/4_analysis_models.txt`, `outputs/4_analysis_controls_full.txt`, `outputs/4_analysis_controls_extra_seeds.txt`, `outputs/1_features.txt`.

| Block | Model | Captions, direction (%) | Captions, noun (%) | Vertical, CLC wording (%) | Vertical, new wording (%) | Horizontal, CLC wording (%) | Horizontal, new wording (%) | VSR (%) | Flips (%) |
|---|---|---|---|---|---|---|---|---|---|
| Cross-entropy | None | 95.8 | 99.6 | 66.8 | 63.2 | 47.7 | 49.8 | 62.0 | 0.0 |
| Cross-entropy | ORT | 96.2 ± 0.3 | 99.6 ± 0.1 | 65.9 ± 1.3 | 68.1 ± 1.9 | 47.7 ± 1.1 | 50.0 ± 0.3 | 57.8 ± 4.4 | 0.0 ± 0.0 |
| Cross-entropy | ORT + CLC | 60.4 ± 0.8 | 99.5 ± 0.2 | 53.4 ± 3.1 | 60.8 ± 6.1 | 50.9 ± 2.3 | 49.4 ± 2.2 | 57.9 ± 4.4 | 0.4 ± 0.2 |
| Cross-entropy | Signed | 96.4 ± 0.5 | 99.5 ± 0.1 | 68.9 ± 1.4 | 65.9 ± 1.5 | 47.7 ± 1.1 | 48.0 ± 0.7 | 63.1 ± 1.7 | 5.8 ± 1.4 |
| Cross-entropy | Signed + CLC | 97.6 ± 0.2 | 99.5 ± 0.2 | 98.1 ± 0.6 | 89.5 ± 2.8 | 96.4 ± 0.2 | 92.6 ± 0.6 | 74.9 ± 1.2 | 92.3 ± 1.3 |
| Self-critical training | None | 64.1 | 83.2 | 56.3 | 47.9 | 48.0 | 47.0 | 56.2 | 0.0 |
| Self-critical training | ORT | 68.7 ± 5.3 | 85.0 ± 1.6 | 57.1 ± 2.1 | 53.4 ± 1.4 | 48.3 ± 2.4 | 50.3 ± 1.4 | 55.9 ± 0.5 | 0.1 ± 0.0 |
| Self-critical training | ORT + CLC | 45.7 ± 2.4 | 98.2 ± 0.1 | 50.8 ± 2.7 | 54.4 ± 2.7 | 48.2 ± 2.9 | 50.2 ± 1.1 | 52.3 ± 5.9 | 0.6 ± 0.3 |
| Self-critical training | Signed | 75.6 ± 2.9 | 90.2 ± 1.6 | 59.9 ± 1.5 | 56.6 ± 3.3 | 49.2 ± 2.1 | 50.0 ± 0.9 | 53.7 ± 0.0 | 5.4 ± 1.3 |
| Self-critical training | Signed + CLC | 97.3 ± 0.6 | 98.1 ± 0.4 | 98.1 ± 0.3 | 73.0 ± 6.5 | 95.6 ± 0.1 | 91.0 ± 3.8 | 80.2 ± 3.6 | 90.3 ± 2.2 |
| Ensembles of three seeds | ORT, ens. | 65.5 |  | 59.8 | 54.7 | 47.6 | 50.9 | 57.9 | 0.2 |
| Ensembles of three seeds | Signed + CLC, ens. | 98.0 |  | 98.2 | 72.2 | 96.3 | 95.4 | 83.5 | 93.0 |
| Pretrained captioners | BLIP-L | 97.6 |  | 65.2 | 68.4 | 48.6 | 52.2 | 75.2 |  |
| Pretrained captioners | GIT-L | 95.1 |  | 61.0 | 55.5 | 49.2 | 50.4 | 60.3 |  |

## Caption quality in the full study

![Caption quality in the full study](../figures/fig4_reward.png)

Table 8. Region and grid features, Karpathy test split, mean and standard deviation over seeds. Fig. 4 shows the tests of direction and CIDEr-D before and after self-critical training.

Code: `notebooks/3_studies.ipynb`, `notebooks/4_analysis.ipynb`. Output: `outputs/4_analysis_models.txt`, `outputs/4_analysis_spice.txt`.

| Block | Encoder | Seeds | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE |
|---|---|---|---|---|---|---|---|---|
| Cross-entropy | None | 1 | 77.7 | 39.4 | 31.2 | 60.0 | 134.6 | 24.2 |
| Cross-entropy | ORT | 3 | 77.9 ± 0.2 | 39.3 ± 0.1 | 31.2 ± 0.1 | 60.0 ± 0.1 | 134.0 ± 0.5 | 24.3 ± 0.1 |
| Cross-entropy | ORT + CLC | 3 | 79.2 ± 0.1 | 40.5 ± 0.1 | 31.3 ± 0.1 | 60.5 ± 0.0 | 136.1 ± 0.0 | 24.3 ± 0.1 |
| Cross-entropy | Signed | 3 | 77.9 ± 0.2 | 39.5 ± 0.3 | 31.4 ± 0.1 | 60.3 ± 0.2 | 134.5 ± 0.4 | 24.3 ± 0.1 |
| Cross-entropy | Signed + CLC | 3 | 78.1 ± 0.2 | 39.5 ± 0.2 | 31.3 ± 0.1 | 60.2 ± 0.1 | 134.3 ± 0.4 | 24.2 ± 0.1 |
| Self-critical training | None | 1 | 82.4 | 42.4 | 29.5 | 60.9 | 140.5 | 23.1 |
| Self-critical training | ORT | 3 | 84.6 ± 0.2 | 43.3 ± 0.2 | 30.9 ± 0.2 | 61.6 ± 0.1 | 148.2 ± 1.0 | 24.8 ± 0.3 |
| Self-critical training | ORT + CLC | 3 | 84.6 ± 0.1 | 43.3 ± 0.2 | 31.4 ± 0.0 | 62.0 ± 0.0 | 150.2 ± 0.4 | 25.5 ± 0.1 |
| Self-critical training | Signed | 3 | 84.5 ± 0.1 | 43.2 ± 0.2 | 31.2 ± 0.1 | 61.8 ± 0.1 | 149.3 ± 0.5 | 25.3 ± 0.1 |
| Self-critical training | Signed + CLC | 3 | 84.4 ± 0.0 | 43.0 ± 0.2 | 31.3 ± 0.0 | 61.7 ± 0.1 | 149.3 ± 0.4 | 25.4 ± 0.1 |
| Ensembles of three seeds | ORT, ens. | 3 | 85.4 | 44.7 | 31.3 | 62.3 | 151.3 | 25.2 |
| Ensembles of three seeds | Signed + CLC, ens. | 3 | 85.1 | 44.3 | 31.7 | 62.4 | 152.6 | 25.8 |

## Captions for turned boxes

Table 9. Captions of the signed encoder with CLC after self-critical training (first seed) for the true layout and for the boxes turned upside down, with the same image content. The rows are the first ten test images whose caption relates two COCO classes vertically.

Code: `src/captioning/controls.py`. Output: the TURNED lines that notebooks/4_analysis.ipynb prints.

| True layout | Boxes upside down |
|---|---|
| a little girl standing on top of a refrigerator | a little girl standing underneath a refrigerator |
| a bottle of wine sitting on top of a luggage rack | a bottle of wine stops on a rack of a suitcase |
| a cell phone sitting on top of a table | a cell phone sitting underneath a table |
| two slices of pizza sitting on top of a table | two slices of pizza with cheese and on a table |
| a laptop computer sitting on top of a wooden table | a laptop computer sitting underneath a wooden a wooden table |
| a small plane flying over a building with a clock tower | a small plane flying below a building on a over a sky |
| a book sitting on top of a bed | a book laying underneath a bed |
| a black cat sitting on top of a toilet | a black cat drinking water from a toilet |
| a cat sitting on top of a computer keyboard | a cat sitting on a computer keyboard over a desk |
| a person's hand on top of a toilet | a person over a over a over a over over a over over a over a over a over a |

## Comparison with published captioners

Table 10. Published single models on the Karpathy test split after training with CIDEr-D as the reward, as reported in the cited papers, and two models of this work (means over three seeds).

Code: `src/reporting/tables.py`. Output: `data/references.bib`, `outputs/4_analysis_models.txt`, `outputs/4_analysis_spice.txt`.

| Block | Model | Visual features | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE | Source |
|---|---|---|---|---|---|---|---|---|---|
| Decoder trained on COCO, region features | Up-Down | regions | 79.8 | 36.3 | 27.7 | 56.9 | 120.1 | 21.4 | [link](https://doi.org/10.1109/CVPR.2018.00636) |
| Decoder trained on COCO, region features | GCN-LSTM | regions | 80.5 | 38.2 | 28.5 | 58.3 | 127.6 | 22.0 | [link](https://doi.org/10.1007/978-3-030-01264-9_42) |
| Decoder trained on COCO, region features | ORT | regions | 80.5 | 38.6 | 28.7 | 58.4 | 128.3 | 22.6 |  |
| Decoder trained on COCO, region features | AoANet | regions | 80.2 | 38.9 | 29.2 | 58.8 | 129.8 | 22.4 | [link](https://doi.org/10.1109/ICCV.2019.00473) |
| Decoder trained on COCO, region features | Meshed-memory | regions | 80.8 | 39.1 | 29.2 | 58.6 | 131.2 | 22.6 | [link](https://doi.org/10.1109/CVPR42600.2020.01059) |
| Decoder trained on COCO, region features | X-LAN | regions | 80.8 | 39.5 | 29.5 | 59.2 | 132.0 | 23.4 | [link](https://doi.org/10.1109/CVPR42600.2020.01098) |
| Decoder trained on COCO, region features | X-Transformer | regions | 80.9 | 39.7 | 29.5 | 59.1 | 132.8 | 23.4 | [link](https://doi.org/10.1109/CVPR42600.2020.01098) |
| Decoder trained on COCO, region features | DRT | regions | 81.7 | 40.4 | 29.5 | 59.3 | 133.2 | 23.3 | [link](https://doi.org/10.1145/3474085.3475607) |
| Decoder trained on COCO, region features | DLCT | regions, grid | 81.4 | 39.8 | 29.5 | 59.1 | 133.8 | 23.0 | [link](https://doi.org/10.1609/aaai.v35i3.16328) |
| Decoder trained on COCO, region features | VRST | regions, grid | 82.6 | 40.6 | 30.0 | 60.0 | 138.9 | 23.7 | [link](https://doi.org/10.1038/s41598-025-28290-1) |
| Decoder trained on COCO, later features | Transformer | CLIP ViT-L/14 | 83.4 | 42.0 | 30.0 | 60.6 | 140.3 | 23.5 | [link](https://doi.org/10.1109/ICCV51070.2023.00282) |
| Decoder trained on COCO, later features | CaMEL | CLIP | 82.8 | 41.3 | 30.2 | 60.1 | 140.6 | 23.9 | [link](https://doi.org/10.1109/ICPR56361.2022.9955644) |
| Decoder trained on COCO, later features | PMA-Net | CLIP ViT-L/14 | 83.8 | 43.0 | 30.6 | 61.1 | 144.1 | 24.0 | [link](https://doi.org/10.1109/ICCV51070.2023.00282) |
| Decoder trained on COCO, later features | PTSN | Swin-L, fine-tuned | 83.6 | 41.7 | 30.4 | 60.2 | 144.2 | 23.7 | [link](https://doi.org/10.1145/3503161.3548024) |
| Decoder trained on COCO, later features | GRIT | both, fine-tuned | 84.2 | 42.4 | 30.6 | 60.7 | 144.2 | 24.3 | [link](https://doi.org/10.1007/978-3-031-20059-5_10) |
| Decoder trained on COCO, later features | CSA-Net | regions, prompts |  |  |  |  | 145.2 |  | [link](https://doi.org/10.1109/TCSVT.2023.3343520) |
| This work | ORT, this work | SigLIP 2, both | 84.6 | 43.3 | 30.9 | 61.6 | 148.2 | 24.8 |  |
| This work | Signed + CLC, this work | SigLIP 2, both | 84.4 | 43.0 | 31.3 | 61.7 | 149.3 | 25.4 |  |
| Decoder pretrained on web data | GIT | 0.8 billion pairs |  | 44.1 | 32.2 |  | 151.1 | 26.3 |  |
| Decoder pretrained on web data | OFA | 20 million pairs |  | 44.9 | 32.5 |  | 154.9 | 26.6 |  |
| Decoder pretrained on web data | mPLUG | 14 million pairs |  | 46.5 | 32.0 |  | 155.1 | 26.0 | [link](https://doi.org/10.18653/v1/2022.emnlp-main.488) |
