"""
Pretrained-CNN feature extractor (transfer learning, no training of the
backbone needed).

We use MobileNetV2 pretrained on ImageNet as a fixed feature extractor:
strip the classification head, global-average-pool the last conv block, and
use the resulting 1280-d vector as a generic "what does this image look
like" embedding. We never fine-tune the backbone -- with only ~100 labeled
photos, training a small classifier (Logistic Regression) on top of frozen
embeddings is far more reliable than fine-tuning a deep net, and it's almost
free to compute (one forward pass, no backward pass, no GPU required).

MobileNetV2 was chosen (over e.g. ResNet50) specifically because it is small
and fast enough to be plausible on a phone (the assignment explicitly says
"it will eventually run on a phone"): ~3.4M parameters, ~300M FLOPs,
single-digit-ms inference on a laptop CPU, and it has an official mobile
export path (TorchScript / ONNX / Core ML / TFLite) if you later want to run
it on-device instead of on a server.

If torch/torchvision are not installed, `embed` raises a clear ImportError
the first time it's called -- train.py and predict.py handle that
gracefully via the --no-cnn flag (classic features only).
"""

from __future__ import annotations

import numpy as np

_model = None
_preprocess = None
_device = None


def _lazy_load():
    global _model, _preprocess, _device
    if _model is not None:
        return

    import torch
    from torchvision import models, transforms

    _device = torch.device("cpu")  # CPU is plenty fast for one image at a time

    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
    net = models.mobilenet_v2(weights=weights)
    net.classifier = torch.nn.Identity()  # drop the 1000-way head, keep 1280-d pooled features
    net.eval()
    net.to(_device)

    _model = net
    _preprocess = weights.transforms()  # official resize/crop/normalize for this checkpoint


def embed(image_path: str) -> np.ndarray:
    """Return a 1280-d np.float32 embedding for the given image."""
    _lazy_load()
    import torch
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    x = _preprocess(img).unsqueeze(0).to(_device)

    with torch.no_grad():
        feats = _model(x)  # (1, 1280)

    return feats.squeeze(0).cpu().numpy().astype(np.float32)


EMBED_DIM = 1280
