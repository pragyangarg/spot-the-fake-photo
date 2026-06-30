# Spot the Fake Photo -- "is this a screen recapture?" detector

Decides whether an image is a **real photo** or a **photo-of-a-screen**
(someone re-photographing a phone/laptop/printout instead of the real
thing). Outputs a single 0..1 score (1 = screen).

## Approach (the short version)

A small **logistic regression** classifier on top of:

1. **12 classic forensic features** (`src/features.py`) -- moire/periodicity
   from a 2D FFT, sharpness (Laplacian variance, edge density), color &
   dynamic-range stats (saturation, clipped-highlight/glare fraction, gamut
   spread, channel correlation), and gradient-banding. These directly target
   the cues the brief calls out: *"screen texture, glare, slightly-off
   colours."* Pure numpy/scipy/PIL, no model weights, a few ms per image.
2. **(optional, on by default) a frozen, pretrained MobileNetV2 embedding**
   (`src/embeddings.py`, ImageNet weights via `torchvision`, no training of
   the CNN itself) -- catches anything visually distinctive the hand-crafted
   features miss, at the cost of one extra forward pass (~15-40ms CPU, no
   GPU needed).

The two feature sets are concatenated, the CNN part is dimensionality-reduced
with PCA (fit only on your training images, to avoid 1280 CNN numbers
swamping 12 hand-crafted ones on a ~100-image dataset), scaled, and fed to
`LogisticRegression`. Total saved model is a few hundred KB.

Why this design, given "~1 day, not very difficult, pretrained model OK":
- The CNN backbone is never trained/fine-tuned -- only a linear head on top
  of frozen embeddings, which is fast to fit (seconds, not GPU-hours) and
  well suited to a tiny labeled set.
- The classic features alone are usually enough to clear 95% on this task
  (recapture artifacts are physically distinctive), and they're free to
  compute, so they're kept even when the CNN is enabled -- worst case they
  add a small accuracy margin and a backup signal that still works if you
  ever rip out `torch` for a phone build (`python train.py --no-cnn`).

## 1. Set up

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## 2. Collect data (~30-60 min)

Using your phone:
- ~50 **real** photos of ordinary things (varied subjects/lighting/angles) → `data/real/`
- ~50 **screen** photos: photograph a phone, laptop, or TV screen (and/or a
  printout) showing a picture → `data/screen/`

More variety (lighting, distance, angle, different screens/printers) =
better generalization to the graders' held-out photos. Any common image
format works (jpg/png/heic/webp).

```
data/
├── real/      <- your ~50 real photos
└── screen/    <- your ~50 screen/printout recapture photos
```

## 3. Train

```bash
python train.py              # classic features + pretrained CNN embedding (recommended)
# or
python train.py --no-cnn     # classic features only -- no torch needed, smallest/cheapest/fastest
```

This prints a **stratified k-fold cross-validated accuracy** (not training
accuracy -- each prediction is made by a model that never saw that image
during fitting, which is the honest way to estimate accuracy on a dataset
this small), a confusion matrix, and which images (if any) were
misclassified. It then refits on all your data and saves
`models/classifier.joblib`, plus `models/training_report.txt` with the
headline numbers to paste into `note.md`.

If cross-validated accuracy is below 95%:
- Check the misclassified-image list train.py prints -- often a few photos
  taken at an unusual angle/distance, or a screen photo with the bezel
  cropped out, account for most errors. Add a few similar examples and
  retrain.
- Make sure both folders have genuine variety (not 50 photos of the same
  desk from the same spot).
- Try the other mode (`--no-cnn` vs. default) -- whichever generalizes
  better on your data is the one to ship.

## 4. Predict (the required interface)

```bash
python predict.py path/to/image.jpg
# -> 0.93
```

Prints one float in `[0, 1]`: closer to 1 = more likely a screen recapture.

## 5. Measure latency + cost (required numbers)

```bash
python benchmark_latency.py data/real/<some_photo>.jpg --runs 30
```

Prints mean/median/p95 ms-per-image on this machine (model already loaded,
matching how it'd run in a long-lived server/app process) and a rough
cloud-cost-per-1k/1M-images estimate. Edit the `cpu_hour_cost` assumption at
the top of the cost section for your own target instance type. Paste the
printed numbers into `note.md`.

## 6. Write your note

Fill in `note.md` (template provided) with: approach, your honest
cross-validated accuracy (from step 3), latency + cost (from step 5), and
what you'd improve with more time. That's what gets sent alongside the code.

## Project layout

```
.
├── README.md                 <- this file
├── note.md                   <- half-page submission note (fill in numbers after training)
├── requirements.txt
├── predict.py                <- required entrypoint: python predict.py image.jpg
├── train.py                  <- trains + cross-validates + saves models/classifier.joblib
├── benchmark_latency.py      <- measures ms/image + rough cost/image
├── data/
│   ├── real/                 <- put your ~50 real photos here
│   └── screen/                <- put your ~50 screen/printout photos here
├── models/
│   └── classifier.joblib     <- created by train.py (not checked in -- depends on your photos)
└── src/
    ├── features.py           <- classic forensic features (FFT/moire, sharpness, color, banding)
    ├── embeddings.py         <- pretrained MobileNetV2 embedding (frozen, no training)
    └── pipeline.py           <- shared feature-vector + PartialPCA glue used by train.py/predict.py
```

## Notes for the "more experienced" bonus questions

**Keeping it accurate as cheaters adapt.** Recapture detection is an
arms race: better screens (higher refresh rate, higher resolution, OLEDs
with less moire) and better technique (steady rig, good lighting, careful
framing to hide bezels/glare) erode any single cue over time. Mitigations:
keep collecting hard/adversarial examples (especially ones that fool the
current model) and periodically retrain; combine several independent cues
(frequency-domain + color/dynamic-range + a learned CNN signal, as done
here) so an attacker has to defeat all of them at once, not just one;
monitor the live score distribution for drift (a rising rate of
borderline 0.4-0.6 scores is an early warning a new device/technique is
slipping through); and treat very high-confidence fraud scores differently
from borderline ones operationally (auto-block vs. flag-for-review).

**Making it tiny/fast enough for a phone.** Drop the CNN branch
(`--no-cnn`) entirely for an on-device build -- the classic features are
pure numpy-equivalent vector/matrix math (FFT, Laplacian, histograms) that
ports directly to on-device code (Swift/Kotlin/C++) with no model file at
all, sub-millisecond on a phone CPU, and zero marginal cost. If the CNN
branch's extra accuracy margin is worth keeping, export MobileNetV2 to
TFLite/Core ML with int8 post-training quantization (~3-4x smaller, faster
on mobile NPUs/DSPs than fp32 PyTorch) instead of shipping a full PyTorch
runtime.

**Choosing the cutoff score.** Pick the threshold from the ROC/precision-
recall curve on your validation folds, not by default 0.5 -- and pick it
based on the cost of each error type, not raw accuracy. Falsely flagging an
honest user (false positive) is usually more costly (angry users, support
tickets) than missing a cheater occasionally (false negative), so in
production you'd typically pick a higher threshold (e.g. the score where
precision on the "screen" class is ~98-99%) and route the resulting
borderline cases (just below that threshold) to manual review rather than
auto-rejecting on a coin-flip-confidence score.
