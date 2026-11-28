import os
import json
import argparse
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from common import (CLASSES, load_dataset, run_cv, print_summary,
                    save_confusion_matrix, save_pos_neg_grids)

IMG_SIZE = 256      
STEP = 8            
PATCH = 16         
VOCAB_SIZES = [10, 50, 100, 200, 400]
KMEANS_SAMPLES = 100_000  


def dense_sift(path, sift):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    kps = [cv2.KeyPoint(float(x), float(y), PATCH)
           for y in range(STEP, IMG_SIZE - STEP + 1, STEP)
           for x in range(STEP, IMG_SIZE - STEP + 1, STEP)]
    _, desc = sift.compute(img, kps)
    return desc.astype(np.float32)


def bovw_histograms(desc_list, kmeans, k):
    H = np.zeros((len(desc_list), k), dtype=np.float32)
    for i, d in enumerate(desc_list):
        words = kmeans.predict(d)
        h = np.bincount(words, minlength=k).astype(np.float32)
        H[i] = h / (h.sum() + 1e-8)          
    return H


def main(args):
    os.makedirs(args.out, exist_ok=True)
    paths, y = load_dataset(args.data)
    print(f"Loaded {len(paths)} images, classes = {CLASSES}")

    sift = cv2.SIFT_create()
    descs = [dense_sift(p, sift) for p in paths]
    print(f"Dense SIFT: {descs[0].shape[0]} descriptors/image, dim {descs[0].shape[1]}")

    rng = np.random.default_rng(0)
    results, lines = {}, []
    for k in VOCAB_SIZES:
        def fit_fold(tr, te, k=k):
            
            pool = np.vstack([descs[i] for i in tr])
            sample = pool[rng.choice(len(pool), min(KMEANS_SAMPLES, len(pool)), replace=False)]
            km = MiniBatchKMeans(n_clusters=k, random_state=0, batch_size=4096, n_init=3).fit(sample)
            return (bovw_histograms([descs[i] for i in tr], km, k),
                    bovw_histograms([descs[i] for i in te], km, k))

        make_model = lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=10000))
        summary, cm, scores = run_cv(None, y, make_model, n_repeats=args.repeats, fit_fold=fit_fold)
        results[k] = {"summary": summary, "cm": cm.tolist()}
        lines.append(print_summary(f"K={k}", summary))
        save_confusion_matrix(cm, f"Dense SIFT BoVW (K={k})", os.path.join(args.out, f"cm_K{k}.png"))
        save_pos_neg_grids(paths, y, scores, os.path.join(args.out, f"pos_neg_K{k}"), f"K{k}")

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="results/assignment1")
    ap.add_argument("--repeats", type=int, default=3)
    main(ap.parse_args())
