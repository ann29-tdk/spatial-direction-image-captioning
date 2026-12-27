# Code

## Features, models and training: `src/captioning`

| File | What it does | Main functions |
|---|---|---|
| `common.py` | phrases with a direction and their opposites, the vocabulary, sentences about pairs of boxes | `find_phrases`, `reverse_caption`, `Vocab`, `relation_of`, `statement`, `pick_pairs` |
| `prepare.py` | Karpathy split, captions, vocabulary, ground-truth boxes and VSR statements | `split_ids`, `ground_truth`, `spatial_benchmark`, `tokenize` |
| `detector.py` | saves YOLO-World with the class names of the study | |
| `extract.py` | detected regions, one feature for each region, a grid of features for the image | `Detector`, `Pipeline`, `calibrate`, `run` |
| `data.py` | batches, statements for the layout contrast, reflection of the boxes | `Store`, `Batches`, `Contrast`, `reflect` |
| `model.py` | encoder variants, decoder, sampling and beam search | `displacement`, `relation`, `sector`, `EncoderLayer`, `Captioner`, `search` |
| `reward.py` | CIDEr-D on the GPU for self-critical training | `CiderD` |
| `train.py` | cross-entropy and self-critical training with the layout contrast | `contrast`, `caption_loss`, `validate` |
| `evaluate.py` | caption metrics, choice between two sentences, changes under a reflection, direction in generated captions | `forced_choice`, `probes`, `stated_directions`, `directional_precision`, `coco_metrics` |
| `pretrained.py` | the same choices for BLIP-L and GIT-L | `Blip`, `Git`, `choose` |
| `jobs.py` | list of the runs of a study | `runs` |
| `schedule.py` | shares the runs between two GPUs and stops before the time limit | `ready`, `main` |
| `choose.py` | picks the settings from the trials by the rule of the paper | `results`, `choose`, `decide` |
| `report.py` | one line for each model and bootstrap intervals for differences | `collect`, `bootstrap`, `row_of`, `pooled` |
| `controls.py` | noun control, captions written again for turned boxes, directions checked against the boxes, broken captions | `wrong_object`, `rewrite`, `compare`, `broken`, `verdicts`, `ratio` |
| `metric_study.py` | edits of human captions, seven metrics and the regression for the cost of a wrong direction | `swap`, `candidates`, `cost` |

### Options

| Script | Options (default) |
|---|---|
| `prepare.py` | `--coco`, `--out`, `--max-ref` (50), `--limit` (0), `--skip-vsr` |
| `extract.py` | `--out`, `--detector` (detector.pt), `--grid` (google/siglip2-so400m-patch14-384), `--region` (google/siglip2-base-patch32-256), `--side` (9), `--regions` (30), `--shard` (0), `--shards` (1), `--batch` (32), `--workers` (8), `--stage` calibrate or run, `--deadline` |
| `train.py` | `--data`, `--out`, `--stage` xe or rl, `--init`, `--geometry` none, unsigned, discrete or signed (signed), `--readout` (1), `--tokens` region, grid or both (both), `--contrast` (0), `--contrast-from` (1), `--mirror` (1), `--layers` (3), `--dim` (512), `--drop` (0.1), `--epochs` (12), `--batch` (64), `--lr`, `--warmup` (2000), `--smoothing` (0.1), `--samples` (5), `--sharpen` (1.0), `--ema` (0.9995), `--seed` (1), `--beam` (3), `--check-every` (1), `--max-len` (20), `--deadline` |
| `evaluate.py` | `--data`, `--checkpoint`, `--out`, `--part` val or test (test), `--beam` (5), `--spice` |
| `controls.py` | `--data`, `--runs`, `--objects`, `--rewrite`, `--compare`, `--out` |
| `report.py` | `--runs`, `--match`, `--compare`, `--out` |
| `pretrained.py` | `--data`, `--images`, `--kind` blip or git, `--name`, `--out` |
| `metric_study.py` | `--coco`, `--out`, `--clip` (openai/clip-vit-base-patch32), `--skip` |

### Encoder variants

| Name in the outputs | Geometry | Readout | Name in the paper |
|---|---|---|---|
| `none` | none | 0 | None |
| `ort` | unsigned | 0 | Unsigned gate (ORT) |
| `unsigned` | unsigned | 1 | Unsigned |
| `discrete` | discrete | 1 | Eight directions |
| `gate` | signed | 0 | Signed gate |
| `signed` | signed | 1 | Signed |
| ending `_c` | the same encoder trained with the layout contrast | | + CLC |
| `signed_t` | signed, trained with reversed captions and without the reflected layout | 1 | Signed, reversed captions only |

## Tables and figures: `src/reporting`

| File | What it makes | Reads |
|---|---|---|
| `make_all.py` | everything below in one step | `outputs`, `results/raw`, `data` |
| `rows.py` | reads the printed lines and compares them with their check sums | `outputs` |
| `tables.py` | LaTeX rows of Tables 1, 4, 5, 6, 7, 8 and 10 | `outputs`, `results/raw/metric_*.json` |
| `pilot.py` | LaTeX rows of Table 3 | `outputs/1_features.txt`, `outputs/3_studies_trials.txt` |
| `export_csv.py` | the CSV files in `results/tables` and `results/raw` | `results/tables/tex`, `outputs`, `data/references.bib` |
| `results_page.py` | `docs/results.md` | `results/tables` |
| `figure_layout.py` | Fig. 1 | nothing, the scene is part of the script |
| `figure_mechanism.py` | Fig. 2 | `outputs/4_analysis_models.txt` |
| `figure_examples.py` | Fig. 3 | `data/whatsup`, `outputs/5_whatsup_a.txt` |
| `figure_reward.py` | Fig. 4 | `outputs/4_analysis_models.txt`, `outputs/4_analysis_controls_*.txt` |
| `style.py` | fonts and line widths of the figures | |

## Checks: `tests/checks.py`

| Check | Paper |
|---|---|
| the encoders without geometry and with unsigned distances give the same output after a reflection of the boxes, the others do not | Proposition 1 |
| the layout contrast of these two encoders is never below 2 log 2 | Proposition 4 |
| every block of the outputs matches its check sum | all tables |
| the tables made from the outputs are the stored ones | Tables 1, 3 to 8 and 10 |
