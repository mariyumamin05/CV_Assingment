import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

CLASSES = ["pizza", "steak", "sushi"]


def load_dataset(root="dataset"):
    """Combine train/ and test/ into one list of (path, label)."""
    paths, labels = [], []
    for split in ["train", "test"]:
        for ci, c in enumerate(CLASSES):
            files = sorted(glob.glob(os.path.join(root, split, c, "*")))
            paths += files
            labels += [ci] * len(files)
    return np.array(paths), np.array(labels)


def run_cv(X, y, make_model, n_splits=5, n_repeats=3, seed=42, fit_fold=None):
    """Repeated Stratified K-Fold CV.
    fit_fold(X_train, X_test) -> (F_train, F_test) lets a method learn features on the
    training fold only (e.g. the BoVW vocabulary). If None, X is used directly.
    Returns metrics per fold, the summed confusion matrix and out-of-fold scores
    averaged over repeats."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    metrics = {"accuracy": [], "precision": [], "recall": [], "f1": []}
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    scores = np.zeros((len(y), len(CLASSES)))
    counts = np.zeros(len(y))

    for tr, te in rskf.split(np.zeros(len(y)), y):
        if fit_fold is not None:
            Ftr, Fte = fit_fold(tr, te)
        else:
            Ftr, Fte = X[tr], X[te]
        clf = make_model()
        clf.fit(Ftr, y[tr])
        pred = clf.predict(Fte)
        metrics["accuracy"].append(accuracy_score(y[te], pred))
        metrics["precision"].append(precision_score(y[te], pred, average="macro", zero_division=0))
        metrics["recall"].append(recall_score(y[te], pred, average="macro", zero_division=0))
        metrics["f1"].append(f1_score(y[te], pred, average="macro", zero_division=0))
        cm += confusion_matrix(y[te], pred, labels=range(len(CLASSES)))
        scores[te] += clf.decision_function(Fte)
        counts[te] += 1

    scores /= counts[:, None]
    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in metrics.items()}
    return summary, cm, scores


def print_summary(name, summary):
    line = f"{name:<40}" + "  ".join(
        f"{k}: {m:.4f} ± {s:.4f}" for k, (m, s) in summary.items())
    print(line)
    return line


def save_confusion_matrix(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def save_pos_neg_grids(paths, y, scores, out_dir, prefix, k=10):
    """For each class c:
    Positives = 10 images of class c with the highest confidence (SVM score) for c.
    Negatives = 10 images NOT of class c with the highest confidence for c
                (hard negatives: the ones the model most wrongly thinks are c)."""
    os.makedirs(out_dir, exist_ok=True)
    pred = scores.argmax(1)
    for ci, c in enumerate(CLASSES):
        pos_idx = np.where(y == ci)[0]
        pos_idx = pos_idx[np.argsort(-scores[pos_idx, ci])][:k]
        neg_idx = np.where(y != ci)[0]
        neg_idx = neg_idx[np.argsort(-scores[neg_idx, ci])][:k]

        fig, axes = plt.subplots(2, k, figsize=(2 * k, 4.8))
        for row, (idxs, tag) in enumerate([(pos_idx, "Positive"), (neg_idx, "Negative")]):
            for j in range(k):
                ax = axes[row, j]
                ax.axis("off")
                if j < len(idxs):
                    i = idxs[j]
                    ax.imshow(Image.open(paths[i]).convert("RGB"))
                    ax.set_title(f"true:{CLASSES[y[i]]}\npred:{CLASSES[pred[i]]}\n"
                                 f"s={scores[i, ci]:.2f}", fontsize=8)
            axes[row, 0].text(-0.3, 0.5, tag, transform=axes[row, 0].transAxes,
                              rotation=90, va="center", fontsize=12)
        fig.suptitle(f"{prefix} - class '{c}': top-{k} positives (top row) / negatives (bottom row)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{prefix}_{c}_pos_neg.png"), dpi=90)
        plt.close(fig)
