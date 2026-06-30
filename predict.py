"""
Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)

Loads the model trained by train.py (models/classifier.joblib): classic
forensic image-forensics features (FFT/moire, sharpness, color/glare,
banding -- see src/features.py) optionally combined with a frozen,
pretrained MobileNetV2 embedding (see src/embeddings.py), fed into a small
logistic-regression head. No internet access or GPU needed at inference
time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).parent))
from src import pipeline as pl  # noqa: E402

MODEL_PATH = Path(__file__).parent / "models" / "classifier.joblib"

_bundle = None


def _load_bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No trained model at {MODEL_PATH}. Run `python train.py` first "
                f"(see README.md)."
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict(image_path: str) -> float:
    bundle = _load_bundle()
    vec = pl.build_vector(image_path, use_cnn=bundle["use_cnn"])
    proba = bundle["pipeline"].predict_proba(vec.reshape(1, -1))[0]
    return float(proba[bundle["label_screen"]])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py some_image.jpg", file=sys.stderr)
        sys.exit(1)
    print(predict(sys.argv[1]))
