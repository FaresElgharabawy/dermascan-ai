# DermaScan-AI

**Skin lesion screening: one photo in, cancer or not cancer out, with the part of the image the model used.**

**Author:** Fares Hisham · AIE231 Neural Networks

![DermaScan-AI: one image in, a verdict, the score and the heat map](screenshot.jpg)

*The page running on a demo image. Educational project, not a medical diagnosis.*

A dermoscopy photo goes into a pretrained CNN. The CNN answers one question: does this lesion look
like cancer, yes or no. It shows its score, tints the part of the photo it used to decide, and says
that in one plain sentence. A small FastAPI app serves the page and the same model over `POST /predict`,
so a website or an app can talk to it later.

---

## 1. What is in here

- **A model.** ResNet-18 pretrained on ImageNet, retrained on HAM10000 to answer cancer / not cancer.
- **A website.** One page: drag or choose a photo, see the verdict, the confidence, the heat map next
  to the original, and one sentence. Plain HTML, CSS and JavaScript, no build step.
- **An API.** `POST /predict` takes an image and returns the call, the score, the sentence and the
  heat map. `GET /docs` has the reference.
- **A notebook.** `notebook/AIE231_SkinCancer_HAM10000.ipynb` does the whole experiment on Colab: data,
  EDA, training, evaluation, explanation, and the results table.

---

## 2. How it works

```text
HAM10000 (10,015 dermoscopy images, 7 diagnoses)
        │
        ▼
metadata CSV ──► 7 diagnoses folded into cancer / not cancer
        │
        ▼
lesion-level split: train 70% / validation 15% / test 15%
        │
        ▼
ResNet-18 (ImageNet) ──► new one-logit head ──► weighted BCE
        │
        ▼
2 frozen epochs, then the whole net with a small backbone LR
        │
        ▼
threshold tuned on validation ──► test metrics
        │
        ▼
Grad-CAM heat map + one sentence ──► FastAPI ──► the page
```

---

## 3. The data

**HAM10000** ("Human Against Machine with 10000 training images"), Tschandl, Rosendahl and Kittler,
*Scientific Data* 5:180161 (2018), from
[Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000): 10,015 dermoscopy images
from 7,470 lesions, about 53% of lesions confirmed by histopathology.

| code | meaning | images | folded into |
| --- | --- | --- | --- |
| nv | melanocytic nevus (benign mole) | 6,705 | not cancer |
| mel | melanoma | 1,113 | **cancer** |
| bkl | benign keratosis | 1,099 | not cancer |
| bcc | basal cell carcinoma | 514 | **cancer** |
| akiec | actinic keratosis / Bowen's disease | 327 | **cancer** (pre-cancerous) |
| vasc | vascular lesion | 142 | not cancer |
| df | dermatofibroma | 115 | not cancer |

That leaves 1,954 cancer images and 8,061 not-cancer images: about one in five is positive.

Two choices worth knowing:

- **akiec sits on the cancer side.** It is pre-cancerous, not malignant. In screening you want a
  pre-cancerous lesion flagged, not quietly cleared, so it counts as positive. The cost is that a few
  false alarms are pre-cancerous lesions. The decision is one constant, `MALIGNANT_CLASSES` in
  `src/data.py`, so it can be flipped in one line.
- **The split is grouped by lesion, not by image.** 10,015 images come from 7,470 lesions, so several
  photos share one lesion. A per-image split would put the same mole in train and test and the scores
  would look far better than the model is.

Dataset licence: CC BY-NC-SA 4.0, non-commercial. The images are not in this repository; the notebook
downloads them from Kaggle.

---

## 4. The model

| | |
| --- | --- |
| Backbone | `resnet18`, ImageNet weights (also `resnet34`, `resnet50`, `efficientnet_b0`) |
| Input | 224x224, ImageNet normalisation |
| Head | dropout 0.2 + one logit |
| Loss | `BCEWithLogitsLoss`, `pos_weight = 4.1` (the class imbalance) |
| Optimiser | AdamW, head 1e-3, backbone 1e-4, cosine decay |
| Schedule | 2 epochs frozen, then 6 fine-tuning, batch 32, mixed precision |
| Augmentation | random crop 0.75 to 1.0, flips, 20 degree rotation, mild colour jitter |
| Selection | best validation ROC-AUC |
| Threshold | tuned on validation (best macro F1, plus a 90% sensitivity cut) |

Why ResNet-18: 10k images is small for a deep network, so a well-behaved pretrained backbone beats a
bigger one that overfits, and it trains in about ten minutes on a free Colab GPU. The head is one
logit because the question is yes or no, and one number is easier to explain than two.

Accuracy is reported but never used for a decision: about 80% of HAM10000 is benign, so "always not
cancer" already scores about 0.80 accuracy and is worthless. Sensitivity, specificity, macro F1,
ROC-AUC and recall inside each of the 7 diagnoses are reported next to it.

---

## 5. Results

> **The numbers come from the notebook run on Colab, not from the machine this repository was built
> on.** That machine has no GPU and no Kaggle access, so the pipeline was only checked end to end on a
> handful of synthetic images, which proves the code runs and says nothing about performance. The
> tables below are left as placeholders on purpose: running the notebook fills them in.

### Test split (filled by the notebook run)

| metric | value |
| --- | --- |
| accuracy | _pending notebook run_ |
| macro F1 | _pending notebook run_ |
| sensitivity (cancer recall) | _pending notebook run_ |
| specificity | _pending notebook run_ |
| ROC-AUC | _pending notebook run_ |
| PR-AUC | _pending notebook run_ |
| confusion matrix (TP / FN / TN / FP) | _pending notebook run_ |
| tuned threshold | _pending notebook run_ |

Recall by original diagnosis, which is where a screening tool shows its weak spot:

| diagnosis | n | flagged as cancer | expected |
| --- | --- | --- | --- |
| mel | _pending_ | _pending_ | cancer |
| bcc | _pending_ | _pending_ | cancer |
| akiec | _pending_ | _pending_ | cancer |
| nv | _pending_ | _pending_ | not cancer |
| bkl | _pending_ | _pending_ | not cancer |
| df | _pending_ | _pending_ | not cancer |
| vasc | _pending_ | _pending_ | not cancer |

Reproduce exactly:

```bash
# train (about 10 minutes on a Colab T4)
python -m src.train --data-dir /content/ham10000 --out-dir runs/resnet18 --epochs 8

# score the held-out test split; prints the table above
python -m src.train --data-dir /content/ham10000 --out-dir runs/resnet18 --evaluate test
```

The second command writes `metrics_test.json`, `metrics_test.md`, `confusion_test.png` and
`roc_test.png` to `runs/resnet18/eval/`.

---

## 6. Files

```text
DermaScan-AI/
├── app.py                  the FastAPI app: serves the page, /predict, /health
├── static/
│   ├── index.html          the page
│   ├── style.css           the stylesheet
│   └── app.js              drag and drop, the fetch call, rendering the result
├── src/
│   ├── data.py             metadata, 7 to 2 mapping, lesion split, transforms
│   ├── model.py            backbone, checkpoints
│   ├── train.py            training, threshold tuning, evaluation
│   └── predict.py          inference, Grad-CAM, the plain sentence
├── notebook/AIE231_SkinCancer_HAM10000.ipynb   the whole experiment on Colab
├── screenshot.jpg          the page, for this README
├── requirements.txt
├── LICENSE
├── PUSH.md                 how to put this on GitHub
└── README.md
```

---

## 7. Run it

### 7.1 Install

```bash
git clone https://github.com/YOUR-USERNAME/dermascan-ai.git
cd dermascan-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 7.2 Get the data

Create a Kaggle account, then **Settings → Create New Token** to download `kaggle.json`, and either
put it in `~/.kaggle/` or let the notebook ask for it. The notebook downloads HAM10000 with `kagglehub`
and finds the folder itself. Manually, unzip so you have:

```text
ham10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/   first half of the images
└── HAM10000_images_part_2/   second half of the images
```

### 7.3 Train

```bash
python -m src.train --data-dir data/ham10000 --out-dir runs/resnet18 --epochs 8
```

Writes `best.pt` (best validation AUC, with the tuned threshold inside), `last.pt`, `history.json`,
`config.json` and `threshold.json`. Add `--arch efficientnet_b0` for a lighter model, `--no-pretrained`
to train from scratch as a baseline.

### 7.4 Evaluate

```bash
python -m src.train --data-dir data/ham10000 --out-dir runs/resnet18 --evaluate test
```

### 7.5 One image from the terminal

```bash
python -m src.predict --checkpoint runs/resnet18/best.pt --image lesion.jpg --save-heatmap heat.png
```

```text
lesion.jpg: cancer  (score 0.873, threshold 0.412)
The model says this image looks like cancer (score 0.87, decision line 0.41, clear of the decision
line). It paid most attention to the centre of the image, and the attention was concentrated.
Educational project, not a medical diagnosis.
```

### 7.6 The website

```bash
mkdir -p models
cp runs/resnet18/best.pt models/best.pt
uvicorn app:app --reload --port 8000
```

Open <http://localhost:8000>, drop a photo in, press **Analyse image**. The API reference is at
<http://localhost:8000/docs>. If no checkpoint is found, the page loads and `/predict` answers `503`
with the reason, so nothing crashes silently.

---

## 8. The API

```bash
curl -X POST http://localhost:8000/predict -F "file=@lesion.jpg"
```

```json
{
  "request_id": "req_9f2c1b4a7d10",
  "probability_cancer": 0.8734,
  "label": "cancer",
  "is_cancer": true,
  "threshold": 0.412,
  "confidence": 0.8734,
  "model": { "arch": "resnet18", "img_size": 224, "trained_on": "HAM10000 (7 diagnoses folded into cancer / not cancer)" },
  "explanation": {
    "sentence": "The model says this image looks like cancer (score 0.87, decision line 0.41, clear of the decision line). It paid most attention to the centre of the image, and the attention was concentrated.",
    "attention": { "region": "centre", "pattern": "concentrated", "share_in_top_region": 0.41, "regions_touched": 3 }
  },
  "heatmap_png_base64": "iVBORw0KGgo...",
  "disclaimer": "Educational project, not a medical diagnosis. Only a dermatologist with a proper examination can rule cancer in or out."
}
```

Shape of the response, not a real run.

| endpoint | what it does |
| --- | --- |
| `GET /` | the page |
| `POST /predict` | image in (jpg, png, webp, up to 10 MB), verdict out |
| `GET /health` | model loaded, checkpoint, architecture, threshold, device |
| `GET /docs` | the API reference |

Errors: `400` unreadable image, `413` over 10 MB, `415` wrong file type, `503` no checkpoint loaded.

---

## 9. Limitations

- **Dermoscopy only.** Every training image came from a dermatoscope. A phone photo is a different
  kind of picture, and the model will still answer.
- **Small, single-source data.** 10,015 images, mostly light skin. Performance on darker skin and other
  populations is unknown and probably worse.
- **Binary framing loses information.** "Cancer" mixes melanoma, basal cell carcinoma and a
  pre-cancerous condition; "not cancer" mixes four benign diagnoses with different follow-up.
- **Label noise.** About half the labels are histopathology; the rest are follow-up or expert
  consensus, so some measured error is disagreement in the labels.
- **Not the official benchmark.** The ISIC 2018 test set is private, so the test split here is a
  held-out slice of the same 10,015 images and the numbers are not comparable with leaderboards.
- **One seed, one split.** Re-running moves the numbers by a few points, especially for the small
  classes.
- **Grad-CAM is a coarse check.** It shows where the last layer looked, not why, and a plausible heat
  map can sit on a hair or a ruler.
- **Not a medical device.** No regulatory clearance and no clinical validation.

---

## 10. Licence

Code: MIT, see [LICENSE](LICENSE). Data: HAM10000, CC BY-NC-SA 4.0, non-commercial.

Putting this on GitHub: [PUSH.md](PUSH.md).
