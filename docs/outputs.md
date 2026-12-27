# Outputs

The files in `outputs` hold the lines that the notebooks printed. A block of results ends with a line such as `ROW check 67 227887fb09ec`, which gives the number of lines and the first twelve digits of the SHA-256 sum of these lines. `src/reporting/rows.py` stops when a sum does not match.

Notebook 4 was run in parts, for the first models, for the extra seeds and for SPICE, so its results are spread over five files. `1_features.txt` and `2_metric_study.txt` are parts of the full logs with the time of each line in front.

| File | Content |
|---|---|
| `1_features.txt` | log of notebook 1: features, first round of trials, tests of BLIP-L and GIT-L |
| `2_metric_study.txt` | last lines of notebook 2, whose full result is `results/raw/metric_study.json` |
| `3_studies_trials.txt` | second round of trials (`p_` names) and the first list of the mechanism study |
| `4_analysis_models.txt` | scores of all 67 models and 250 differences |
| `4_analysis_controls_mechanism.txt` | controls for the models of the mechanism study |
| `4_analysis_controls_full.txt` | controls for the models of the full study |
| `4_analysis_controls_extra_seeds.txt` | controls for seeds 2 and 3 of the variants that were first trained once |
| `4_analysis_spice.txt` | SPICE for the models of the full study |
| `5_whatsup_a.txt`, `5_whatsup_b.txt` | the two subsets of the What'sUp photographs |

## Names of the models

`f_signed_c_s2_rl_test` is the full study (`f`, `m` for the mechanism study), the signed encoder with the contrast (`signed_c`), seed 2, after self-critical training (`rl`), on the Karpathy test split. `ensemble` averages the word probabilities of three seeds. `docs/code.md` lists the variants.

## Lines

| First word | Columns |
|---|---|
| `ROW` | model, BLEU-1, BLEU-4, METEOR, ROUGE-L, CIDEr-D, SPICE (a dash here, see `SPICE`), then the share of right choices in seven tests, then the share of choices that changed when the boxes were reflected, then the number of captions with a vertical direction, the number that the boxes can check and the share of these with the right direction |
| `TEST` | two models, measure, difference of the first and the second, limits of the 95% interval |
| `SPICE` | model, SPICE, its relation part, its object part, its attribute part |
| `STEST` | the same as `TEST` for SPICE and its relation part |
| `OBJECT` | model, number of human captions, share preferred to a copy with one noun replaced, share preferred to a copy with the direction reversed |
| `STATED` | model, number of checked captions and share with the right direction for classes with one box each, the same for all classes whose boxes agree |
| `SDIFF` | two models, difference in the last share of `STATED`, limits of the 95% interval |
| `REWRITE` | model, captions written again for turned boxes, share with the opposite relation, with the same relation, with neither, share of captions that come out the same as in the test when the boxes are not turned |
| `BROKEN` | model, captions, share of broken sentences for the true layout and for the turned boxes |
| `WHATSUP`, `WHATSUPFULL` | model, then for each pair of positions the share of right choices, the share that changed when the boxes were reflected and the share of photograph pairs with both choices right |
| `GAP` | two groups of three seeds, pair of positions, difference, limits of the 95% interval |
| `FOUR` | model, choice among the four captions of a set: right photographs, right pairs, right sets, then the same after the mean score of each caption on 100 validation images was subtracted |
| `CAND` | set and position of a photograph, caption, size, score differences of the two models for the detected and the reflected boxes, detected boxes |

The seven tests of `ROW` are human captions against their reversal, statements about vertical and horizontal pairs of boxes in the wording of the contrast (`seen`), the same in new wording (`unseen`), VSR statements on held-out images and all VSR statements with a reversible relation.

## Files in `results/raw`

| File | One row for each |
|---|---|
| `models.csv` | trained model, with every score of the `ROW` lines and SPICE |
| `differences.csv` | compared pair of models and measure, with the 95% interval and the file it came from |
| `photographs.csv` | model and pair of positions of the What'sUp photographs |
| `photographs_four_captions.csv` | model and subset, choice among four captions |
| `metric_study.json`, `metric_spice_parts.json` | results of notebook 2 |
