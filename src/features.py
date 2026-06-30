"""
Classic, hand-crafted "forensic" features for telling a real photo apart from a
photo-of-a-screen (a "recapture").

Why these specific signals
---------------------------
When you photograph a screen instead of the real world, you are photographing
light coming from an *emissive grid of pixels*, through *glass*, displayed by a
*second imaging pipeline* (the original camera + the screen's own processing).
That introduces several physical fingerprints that a direct photo of a real
scene does not have:

1. Moire / periodicity (fft_*):
   The screen's pixel grid + sub-pixel layout beats against the camera
   sensor's own pixel grid, producing faint, regular interference patterns
   (moire). Moire shows up as energy concentrated in narrow rings/peaks in
   the 2D frequency spectrum, away from the centre (DC) and away from the
   smooth falloff you'd see in a natural-image spectrum.

2. Sharpness / double-blur (laplacian_var, edge_density):
   Light passes through two lens systems (display optics/diffuser + camera
   lens) instead of one, and screens have a fixed pixel pitch, so recaptures
   are very often slightly softer / less sharp than a direct photo at the
   same distance, with a different edge-energy profile.

3. Color & dynamic range (sat_*, clip_*, gamut_area, channel_corr):
   Screens cannot reproduce the full dynamic range or color gamut of the
   real world. Recaptures tend to have compressed highlights/shadows, a
   narrower color gamut, and a color cast from the display's white point +
   the ambient room light, often combined with a glare hot-spot off the
   glass.

4. Banding (banding_score):
   8-bit display panels + re-compression by the camera can introduce visible
   gradient banding that a true photo of a continuous real-world gradient
   (sky, wall, skin) usually doesn't have.

None of this requires training a deep model -- it's classic image processing
/ signal analysis, and every feature below is cheap (a few ms on a laptop
CPU, no GPU needed) which is exactly what we want for an on-device,
real-time fraud check.

This module returns a fixed-length numpy feature vector per image. It can be
used on its own (see train.py with --no-cnn) or concatenated with pretrained
CNN embeddings from src/embeddings.py for extra accuracy margin.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

FEATURE_NAMES = [
    "fft_ring_energy",       # energy concentrated in mid-frequency ring (moire)
    "fft_peak_ratio",        # strongest non-DC peak vs mean ring energy (periodicity)
    "fft_high_freq_ratio",   # overall high-frequency energy ratio
    "laplacian_var",         # focus / sharpness measure
    "edge_density",          # fraction of strong-gradient pixels
    "sat_mean",              # mean saturation (HSV)
    "sat_std",               # std of saturation
    "clip_high_frac",        # fraction of near-white clipped pixels (glare)
    "clip_low_frac",         # fraction of near-black clipped pixels
    "gamut_area",            # rough 2D chroma spread (color gamut proxy)
    "banding_score",         # gradient-region histogram-comb score
    "channel_corr",          # correlation between R and B channels (color cast proxy)
]

N_FEATURES = len(FEATURE_NAMES)

_RESIZE = 512  # work at a fixed resolution so features are comparable / fast


def _load_gray_rgb(image_path: str):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((_RESIZE, _RESIZE), Image.BILINEAR)
    rgb = np.asarray(img).astype(np.float32) / 255.0
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return rgb, gray


def _fft_features(gray: np.ndarray):
    win = np.hanning(gray.shape[0])[:, None] * np.hanning(gray.shape[1])[None, :]
    f = np.fft.fftshift(np.fft.fft2(gray * win))
    mag = np.abs(f)
    h, w = mag.shape
    cy, cx = h // 2, w // 2

    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_norm = r / r.max()

    mid_mask = (r_norm >= 0.12) & (r_norm < 0.55)
    high_mask = r_norm >= 0.55

    total = mag.sum() + 1e-8
    mid_energy = mag[mid_mask].sum() / total
    high_energy = mag[high_mask].sum() / total

    ring_vals = mag[mid_mask]
    peak_ratio = float(ring_vals.max() / (ring_vals.mean() + 1e-8)) if ring_vals.size else 0.0

    return float(mid_energy), float(peak_ratio), float(high_energy)


def _sharpness_features(gray: np.ndarray):
    lap = ndimage.laplace(gray)
    lap_var = float(lap.var())

    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    grad_mag = np.hypot(gx, gy)
    thresh = grad_mag.mean() + grad_mag.std()
    edge_density = float((grad_mag > thresh).mean())

    return lap_var, edge_density


def _color_features(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = rgb.max(axis=-1)
    minc = rgb.min(axis=-1)
    sat = np.where(maxc > 1e-6, (maxc - minc) / (maxc + 1e-6), 0.0)
    sat_mean = float(sat.mean())
    sat_std = float(sat.std())

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    clip_high_frac = float((luma > 0.97).mean())
    clip_low_frac = float((luma < 0.03).mean())

    c1 = r - g
    c2 = (r + g) / 2 - b
    gamut_area = float(c1.std() * c2.std())

    channel_corr = float(np.corrcoef(r.flatten(), b.flatten())[0, 1])
    if np.isnan(channel_corr):
        channel_corr = 0.0

    return sat_mean, sat_std, clip_high_frac, clip_low_frac, gamut_area, channel_corr


def _banding_score(gray: np.ndarray) -> float:
    row_diffs = np.diff((gray * 255).astype(np.int16), axis=1)
    hist, _ = np.histogram(row_diffs, bins=64, range=(-32, 32))
    hist = hist.astype(np.float64)
    hist /= hist.sum() + 1e-8
    comb = np.diff(hist)
    return float(np.abs(comb).std())


def extract_features(image_path: str) -> np.ndarray:
    """Return a fixed-length np.float32 vector of classic forensic features."""
    rgb, gray = _load_gray_rgb(image_path)

    fft_ring, fft_peak, fft_high = _fft_features(gray)
    lap_var, edge_density = _sharpness_features(gray)
    sat_mean, sat_std, clip_hi, clip_lo, gamut_area, ch_corr = _color_features(rgb)
    banding = _banding_score(gray)

    feats = np.array(
        [
            fft_ring,
            fft_peak,
            fft_high,
            lap_var,
            edge_density,
            sat_mean,
            sat_std,
            clip_hi,
            clip_lo,
            gamut_area,
            banding,
            ch_corr,
        ],
        dtype=np.float32,
    )
    return feats


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        f = extract_features(p)
        print(p)
        for name, val in zip(FEATURE_NAMES, f):
            print(f"  {name:20s} {val:.5f}")
