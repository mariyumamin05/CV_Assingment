import os
import json
import argparse
import numpy as np
import torch
import timm
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from common import (CLASSES, load_dataset, run_cv, print_summary,
                    save_confusion_matrix, save_pos_neg_grids)

# Hugging Face: https://huggingface.co/timm/<model_name>
MODELS = [
    "resnet50.a1_in1k",                   
    "densenet121.tv_in1k",               
    "efficientnet_b0.ra_in1k",            
    "convnext_tiny.fb_in1k",              
    "vit_base_patch16_224.augreg_in21k",  
]


@torch.no_grad()
def extract_features(model_name, paths, device, batch_size=32):
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**cfg)
    feats = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack([transform(Image.open(p).convert("RGB"))
                             for p in paths[i:i + batch_size]]).to(device)
        feats.append(model(batch).cpu().numpy())
    return np.concatenate(feats)


def main(args):
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths, y = load_dataset(args.data)
    print(f"Loaded {len(paths)} images on {device}")

    results, lines = {}, []
    for name in MODELS:
        cache = os.path.join(args.out, f"feats_{name}.npy")
        if os.path.exists(cache):
            X = np.load(cache)
        else:
            X = extract_features(name, paths, device)
            np.save(cache, X)
        print(f"{name}: feature dim = {X.shape[1]}")

        make_model = lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=10000))
        summary, cm, scores = run_cv(X, y, make_model, n_repeats=args.repeats)
        results[name] = {"summary": summary, "cm": cm.tolist(), "feat_dim": int(X.shape[1])}
        lines.append(print_summary(name, summary))
        save_confusion_matrix(cm, name, os.path.join(args.out, f"cm_{name}.png"))
        save_pos_neg_grids(paths, y, scores, os.path.join(args.out, f"pos_neg_{name}"), name)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="results/assignment2")
    ap.add_argument("--repeats", type=int, default=3)
    main(ap.parse_args())
