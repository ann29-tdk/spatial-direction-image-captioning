# A study of spatial direction in image captioning: evaluation of signed geometric attention and layout contrast in the object relation transformer

Anurag Kumar Thakur and Ravishankar Mehta

Department of Computer Science and Engineering, Birla Institute of Technology, Mesra, Ranchi, India

This repository holds the code, the printed outputs, the results, the tables and the figures of the paper. The Object Relation Transformer (ORT) describes a pair of detected boxes by distances, and a distance has no sign, so its encoder gives the same output for a layout and for its mirror image. The study replaces the distances by signed displacements, passes them on to the decoder and trains with a counterfactual layout contrast (CLC) that reflects the boxes and keeps the image content. It measures what this changes in the captions, in the usual metrics and on photographs from outside COCO.

![The mechanism study](figures/fig2_mechanism.png)

| Measure | ORT | Signed encoder with CLC |
|---|---|---|
| Statements about above and below, regions only | 63.1% | **96.1%** |
| Statements about left and right, regions only | 46.8% | **93.2%** |
| What'sUp photographs, left and right, regions only | 49.5% | **97.1%** |
| Human captions preferred to their reversal after self-critical training | 68.7% | **97.3%** |
| CIDEr-D on the Karpathy test split after self-critical training | 148.2 | **149.3** |

All tables and figures are shown in [`docs/results.md`](docs/results.md).

## Folders

| Folder | Content |
|---|---|
| `notebooks` | five Kaggle notebooks that produced every result |
| `src/captioning` | features, encoder variants, training, tests of direction and the metric study |
| `src/reporting` | scripts that make the tables, figures and CSV files from the printed outputs |
| `outputs` | the printed results of the notebooks, each block with a check sum |
| `results/tables` | Tables 1 to 10 as CSV files, and their LaTeX rows in `tex` |
| `results/raw` | every score of every trained model and every difference with its interval |
| `figures` | Figs. 1 to 4 |
| `data` | sources of the data sets, the references of Table 10 and the four photographs of Fig. 3 |
| `docs` | what each script does, how to read each output, and all results on one page |
| `tests` | checks of the encoder, the contrast, the outputs and the tables |

## From file to paper

| Notebook | Main scripts | Output | Paper |
|---|---|---|---|
| `1_features.ipynb` | `prepare.py`, `detector.py`, `extract.py`, `pretrained.py` | `outputs/1_features.txt` | Table 3, first round, and the rows of BLIP-L and GIT-L in Table 7 |
| `2_metric_study.ipynb` | `metric_study.py` | `outputs/2_metric_study.txt` | Table 1 |
| `3_studies.ipynb` | `model.py`, `train.py`, `reward.py`, `jobs.py`, `schedule.py`, `choose.py` | `outputs/3_studies_trials.txt` | Table 3, second round, and all trained models |
| `4_analysis.ipynb` | `evaluate.py`, `report.py`, `controls.py` | `outputs/4_analysis_*.txt` | Tables 4, 6, 7, 8, 9 and 10, Figs. 2 and 4 |
| `5_whatsup.ipynb` | `evaluate.py`, `extract.py` | `outputs/5_whatsup_*.txt` | Table 5, Fig. 3 |

Table 2 lists the encoder variants of `src/captioning/model.py`, and Fig. 1 is drawn by `src/reporting/figure_layout.py`.

## Tables and figures

Python 3.13 is needed. One command reads the printed outputs, compares each block with its check sum and writes all tables, figures and CSV files again. It takes a few seconds.

```
pip install -r requirements.txt
python src/reporting/make_all.py
```

The checks need PyTorch and no data. They confirm on random layouts that the encoders without a sign do not react to a reflection, that the layout contrast of these encoders stays above 2 log 2, that every output matches its check sum and that the tables come out the same.

```
python tests/checks.py
```

## Notebooks

Everything runs on free Kaggle notebooks.

| Notebook | Hardware | Time | Inputs |
|---|---|---|---|
| `1_features.ipynb` | 2 x T4 | 2.7 h | `awsaf49/coco-2017-dataset` |
| `2_metric_study.ipynb` | CPU | under 1 h | `awsaf49/coco-2017-dataset` |
| `3_studies.ipynb` | 2 x T4 | see below | a data set made from the output of notebook 1 |
| `4_analysis.ipynb` | CPU | about 2.5 h | `awsaf49/coco-2017-dataset`, the data set from notebook 1 and the outputs of notebook 3 |
| `5_whatsup.ipynb` | CPU | 2.3 h for subset A, 1.2 h for subset B | the same as notebook 4 |

Upload a notebook to Kaggle, switch the internet on, choose the accelerator, add the inputs and use "Save & Run All". A run can only read inputs that were added before it started.

Notebook 3 is run three times, in three copies. In its first cell, `DATA` is the name of the data set from notebook 1, and the other line sets the study.

| Study | First cell | GPU time |
|---|---|---|
| Mechanism study | `'mechanism', '@weight', '@start', 8, 12, '@lr', '@sharpen', 0` | about 8 h |
| Full study | `'full', '@weight', '@start', 8, 12, '@lr', '@sharpen', 0` | up to 11.5 h |
| Extra seeds | `'extra', 0.1, 5, 8, 12, 1e-4, 1.5, 2` | about 6.5 h |

The first two studies start with trials on the validation split. When these are finished, `choose.py` applies the rule of the paper to their scores and fills in the values that begin with `@`. The third run uses the values that were chosen and adds seeds 2 and 3 for the variants that the first two studies trained once. In notebooks 4 and 5, `STUDIES` in the first cell is the number of attached runs of notebook 3. Notebook 5 is run once for each subset of What'sUp, with `PART = 'a'` and with `PART = 'b'` in its second cell.

## A single run without Kaggle

With the features in `feat`, from the folder `src/captioning`:

```
python train.py --data feat --out runs/signed_c --stage xe --geometry signed --contrast 0.1 --epochs 8
python train.py --data feat --out runs/signed_c_rl --stage rl --init runs/signed_c/final.pt --contrast 0.1 --epochs 12
python evaluate.py --data feat --checkpoint runs/signed_c_rl/final.pt --out result.json --part test
```

The first round of trials in Table 3 ran with an earlier version of `train.py` that computes the same losses more slowly.

## Citation

[![DOI](https://zenodo.org/badge/1513980716.svg)](https://zenodo.org/badge/latestdoi/1513980716)

`CITATION.cff` holds the reference in machine-readable form.

A. K. Thakur and R. Mehta, A study of spatial direction in image captioning: evaluation of signed geometric attention and layout contrast in the object relation transformer: code and results, version 1.0.0, Zenodo, 2026, https://doi.org/10.5281/zenodo.25692360.

Users of the photographs please also cite Kamath et al., What's "up" with vision-language models? Investigating their struggle with spatial reasoning, EMNLP 2023, https://doi.org/10.18653/v1/2023.emnlp-main.568.

## Licence

The code and the results are available under the MIT licence in `LICENSE`. The data sets and the pretrained models keep the licences of their sources. The photographs in `data/whatsup` belong to the What'sUp benchmark (copyright 2023 Amita Kamath) and come with its MIT licence in the same folder.
