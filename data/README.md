# Data

The data sets are public and are not part of this repository. The notebooks download them or read them from Kaggle.

| Data | Source | Used for |
|---|---|---|
| COCO 2017, images, captions and boxes | Kaggle data set `awsaf49/coco-2017-dataset` | training, all caption metrics, statements about boxes |
| Karpathy split | https://github.com/peteanderson80/bottom-up-attention, `data/genome/coco_splits` | training, validation and test images |
| Visual Spatial Reasoning (VSR) | https://github.com/cambridgeltl/visual-spatial-reasoning, `data/splits/random` | test of direction |
| What'sUp photographs | https://github.com/amitakamath/whatsup_vlms | test on photographs from outside COCO |

| Pretrained model | Used for |
|---|---|
| `yolov8l-worldv2.pt` (Ultralytics) | detected regions |
| `google/siglip2-so400m-patch14-384` | grid features |
| `google/siglip2-base-patch32-256` | region features |
| `openai/clip-vit-base-patch32` | CLIP-S and RefCLIP-S in the metric study |
| `Salesforce/blip-image-captioning-large`, `microsoft/git-large-coco` | comparison in Table 7 |

`whatsup` holds the first set of photographs in the paper on the What'sUp benchmark, which Fig. 3 shows. They are under the MIT licence in that folder, copyright 2023 Amita Kamath. `references.bib` holds the references of the paper, among them the sources of Table 10.
