"""
Train the "is this a photo of a screen?" detector on your own data/real/ and
data/screen/ photos, report an honest cross-validated accuracy, and save the
final model to models/classifier.joblib for predict.py to use.

Usage:
    python train.py                  # full pipeline: classic features + pretrained CNN embedding
    python train.py --no-cnn         # classic forensic features only (no torch needed, fastest/cheapest)
    python train.py --folds 10       # change number of cross-validation folds
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from src import pipeline as pl  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}
LABEL_REAL, LABEL_SCREEN = 0, 1


def gather_paths(data_dir: Path):
    real_dir = data_dir / "real"
    screen_dir = data_dir / "screen"
    real_paths = sorted(p for p in real_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS) if real_dir.exists() else []
    screen_paths = sorted(p for p in screen_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS) if screen_dir.exists() else []
    return real_paths, screen_paths


def build_dataset(real_paths, screen_paths, use_cnn: bool):
    X, y, kept_paths = [], [], []
    all_items = [(p, LABEL_REAL) for p in real_paths] + [(p, LABEL_SCREEN) for p in screen_paths]
    t0 = time.time()
    for i, (p, label) in enumerate(all_items, 1):
        try:
            vec = pl.build_vector(str(p), use_cnn=use_cnn)
        except Exception as e:  # corrupt / unreadable file -> skip, don't crash the run
            print(f"  [skip] {p.name}: {e}")
            continue
        X.append(vec)
        y.append(label)
        kept_paths.append(p)
        print(f"  [{i}/{len(all_items)}] {p.name:40s} label={label}", end="\r")
    print()
    elapsed = time.time() - t0
    print(f"Feature extraction: {len(X)} images in {elapsed:.1f}s "
          f"({1000 * elapsed / max(len(X), 1):.0f} ms/image)\n")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), kept_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-out", default="models/classifier.joblib")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-cnn", action="store_true", help="classic forensic features only, no pretrained CNN")
    ap.add_argument("--pca-components", type=int, default=24)
    args = ap.parse_args()

    use_cnn = not args.no_cnn
    data_dir = Path(args.data_dir)

    real_paths, screen_paths = gather_paths(data_dir)
    print(f"Found {len(real_paths)} real/ photos and {len(screen_paths)} screen/ photos.\n")
    if len(real_paths) < 10 or len(screen_paths) < 10:
        print("WARNING: very little data per class -- collect at least ~50 of each "
              "for a reliable held-out accuracy estimate (see README.md step 1).\n")

    print(f"Extracting features (use_cnn={use_cnn}) ...")
    X, y, kept_paths = build_dataset(real_paths, screen_paths, use_cnn=use_cnn)
    if len(set(y.tolist())) < 2:
        print("ERROR: need photos in both data/real/ and data/screen/.")
        sys.exit(1)

    pipeline = Pipeline([
        ("partial_pca", pl.PartialPCA(classic_dim=pl.CLASSIC_DIM, n_components=args.pca_components)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
    ])

    min_class_count = min((y == LABEL_REAL).sum(), (y == LABEL_SCREEN).sum())
    folds = max(2, min(args.folds, int(min_class_count)))
    if folds != args.folds:
        print(f"(reduced --folds to {folds} to fit your smallest class)")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)

    print(f"\nRunning {folds}-fold stratified cross-validation for an honest accuracy estimate...")
    proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, LABEL_SCREEN]
    preds = (proba >= 0.5).astype(int)

    acc = accuracy_score(y, preds)
    auc = roc_auc_score(y, proba)
    cm = confusion_matrix(y, preds, labels=[LABEL_REAL, LABEL_SCREEN])

    print("\n=== Cross-validated results (held-out folds, not training accuracy) ===")
    print(f"Accuracy : {acc * 100:.1f}%")
    print(f"ROC-AUC  : {auc:.3f}")
    print("Confusion matrix (rows=true, cols=predicted) [real, screen]:")
    print(cm)
    print()
    print(classification_report(y, preds, target_names=["real", "screen"], digits=3))

    # Misclassified files are the most useful debugging signal you can put
    # in your half-page note ("what I'd improve").
    wrong = [(kept_paths[i], y[i], proba[i]) for i in range(len(y)) if preds[i] != y[i]]
    if wrong:
        print(f"{len(wrong)} misclassified image(s):")
        for p, true_label, score in wrong:
            true_name = "screen" if true_label == LABEL_SCREEN else "real"
            print(f"  {p.name:40s} true={true_name:6s} predicted_score={score:.2f}")
    print()

    print("Refitting on all data for the final saved model...")
    pipeline.fit(X, y)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "use_cnn": use_cnn,
        "label_real": LABEL_REAL,
        "label_screen": LABEL_SCREEN,
        "cv_accuracy": acc,
        "cv_auc": auc,
        "n_train_images": len(y),
    }
    joblib.dump(bundle, args.model_out)
    print(f"Saved model to {args.model_out}")

    report_path = Path(args.model_out).parent / "training_report.txt"
    with open(report_path, "w") as f:
        f.write(f"use_cnn: {use_cnn}\n")
        f.write(f"n_real: {(y == LABEL_REAL).sum()}  n_screen: {(y == LABEL_SCREEN).sum()}\n")
        f.write(f"cv_folds: {folds}\n")
        f.write(f"cv_accuracy: {acc * 100:.1f}%\n")
        f.write(f"cv_auc: {auc:.3f}\n")
        f.write(f"confusion_matrix [real,screen]:\n{cm}\n")
    print(f"Saved metrics summary to {report_path} (paste the headline numbers into note.md)")


if __name__ == "__main__":
    main()
