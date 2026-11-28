# Food Image Classification (Pizza / Steak / Sushi)

Two image classification pipelines that both use a **Linear SVM**:

1. **Assignment 1:** Dense SIFT + Bag of Visual Words (BoVW), using 10, 50, 100, 200 and 400 visual words
2. **Assignment 2:** frozen pre-trained CNN/ViT image encodings from Hugging Face, with 5 ImageNet-1K/21K models

## Dataset
300 RGB images in 3 classes (pizza, steak and sushi), 100 per class. The original train and test folders are **combined**, and every model is evaluated with **Repeated Stratified 5-Fold Cross-Validation** (5 folds × 3 repeats = 15 runs). The reported metrics are the **mean ± std** across the 15 folds. Precision, recall and F1 are macro-averaged.

```
dataset/
  train/{pizza,steak,sushi}/*.jpg
  test/{pizza,steak,sushi}/*.jpg
```

## Method

### Assignment 1: Dense SIFT BoVW + Linear SVM
1. Convert each image to grayscale and resize it to 256×256.
2. **Dense SIFT:** place keypoints on a regular grid (step 8 px, patch size 16) and compute a 128-D SIFT descriptor at each one. This gives 961 descriptors per image (OpenCV).
3. **Visual vocabulary:** in each CV fold, run MiniBatch K-Means on 100k descriptors sampled from the **training fold only**, so no test information leaks into the vocabulary. K ∈ {10, 50, 100, 200, 400}.
4. **Encoding:** assign each descriptor to its nearest visual word, then turn the word counts into an L1-normalised histogram (the BoVW vector of length K).
5. **Classifier:** StandardScaler followed by `LinearSVC(C=0.01)`.

### Assignment 2: Pre-trained encodings + Linear SVM
Each model is loaded through `timm` from Hugging Face with `num_classes=0`. This removes the classification head, so the output is the global-pooled feature vector. Images get each model's own preprocessing (resize, crop, normalise). Features are extracted once and then classified with the same StandardScaler + `LinearSVC(C=0.01)` under the same CV protocol.

| Model (Hugging Face `timm/…`) | Pre-training | Feature dim |
|---|---|---|
| `resnet50.a1_in1k` | ImageNet-1K | 2048 |
| `densenet121.tv_in1k` | ImageNet-1K | 1024 |
| `efficientnet_b0.ra_in1k` | ImageNet-1K | 1280 |
| `convnext_tiny.fb_in1k` | ImageNet-1K | 768 |
| `vit_base_patch16_224.augreg_in21k` | ImageNet-21K | 768 |

### Confusion matrix, positives and negatives
* **Confusion matrix:** summed over all test folds.
* **Confidence:** the Linear SVM decision score, averaged over the 3 repeats for each image.
* **Top-10 positives for class c:** the 10 images of class c with the highest score for c.
* **Top-10 negatives for class c:** the 10 images *not* of class c with the highest score for c. These are the hard negatives, i.e. the images the model most confidently mistakes for c.

## Results

### Assignment 1: Dense SIFT BoVW + Linear SVM (Repeated Stratified 5-Fold, 3 repeats)

| Visual words (K) | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| 10  | 0.4489 ± 0.0601 | 0.4502 ± 0.0640 | 0.4478 ± 0.0589 | 0.4428 ± 0.0587 |
| 50  | 0.5844 ± 0.0424 | 0.5882 ± 0.0464 | 0.5857 ± 0.0410 | 0.5805 ± 0.0437 |
| 100 | 0.6089 ± 0.0384 | 0.6116 ± 0.0396 | 0.6102 ± 0.0388 | 0.6080 ± 0.0396 |
| 200 | 0.5933 ± 0.0303 | 0.5996 ± 0.0327 | 0.5953 ± 0.0315 | 0.5904 ± 0.0309 |
| **400** | **0.6178 ± 0.0671** | **0.6252 ± 0.0674** | **0.6182 ± 0.0657** | **0.6147 ± 0.0673** |

Accuracy rises sharply from K=10 to K=50 and then levels off at around 60–62%. A vocabulary of 10 words is too coarse to tell the textures apart. Beyond about 100 words the gains are within one standard deviation. Pizza is the easiest class. Sushi and steak are most often confused with pizza, because grayscale SIFT ignores colour, which is a key cue for these foods.

Confusion matrix (K=400): `results/assignment1/cm_K400.png`
Positives and negatives: `results/assignment1/pos_neg_K400/`

### Assignment 2: Pre-trained encodings + Linear SVM
Run `assignment2_cnn_features_svm.py` to fill in this table. The numbers are written to `results/assignment2/results.txt`.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| resnet50.a1_in1k | | | | |
| densenet121.tv_in1k | | | | |
| efficientnet_b0.ra_in1k | | | | |
| convnext_tiny.fb_in1k | | | | |
| vit_base_patch16_224.augreg_in21k | | | | |

## Usage
```bash
pip install -r requirements.txt

# Assignment 1 (CPU, about 4 min)
python assignment1_dense_sift_bovw.py --data dataset --out results/assignment1

# Assignment 2 (downloads weights from Hugging Face; GPU recommended, CPU works)
python assignment2_cnn_features_svm.py --data dataset --out results/assignment2
```
Both scripts accept `--repeats N` to change the number of CV repetitions (default 3).

## Files
| File | Purpose |
|---|---|
| `common.py` | data loading, Repeated Stratified K-Fold CV, metrics, confusion matrix, positive/negative grids |
| `assignment1_dense_sift_bovw.py` | Dense SIFT + BoVW + Linear SVM |
| `assignment2_cnn_features_svm.py` | pre-trained encodings + Linear SVM |
| `results/` | metrics (`results.txt`, `results.json`), confusion matrices, positive/negative image grids |
