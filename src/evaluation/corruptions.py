"""Deterministic image corruptions for robustness evaluation (applied to the RGB image only; GT unchanged).

Severity 1..5. Each image uses a fixed RNG seeded from (corruption, severity, stem) so every model sees identical inputs.
"""
import hashlib

import cv2
import numpy as np

CORRUPTIONS = ["gaussian_blur", "motion_blur", "jpeg", "gaussian_noise", "low_light", "shadow", "occlusion", "downscale"]


def _rng(name, sev, stem):
    h = hashlib.md5(f"{name}|{sev}|{stem}".encode()).hexdigest()
    return np.random.default_rng(int(h[:8], 16))


def apply(img, name, sev, stem):
    """img: HxWx3 uint8 RGB at original resolution."""
    r = _rng(name, sev, stem)
    h, w = img.shape[:2]
    s = min(h, w) / 512.0  # scale-aware kernel sizes (images range 87..6000 px)
    if name == "gaussian_blur":
        sigma = [1, 2, 3, 4, 6][sev - 1] * s
        return cv2.GaussianBlur(img, (0, 0), sigma)
    if name == "motion_blur":
        k = max(3, int([7, 11, 15, 21, 29][sev - 1] * s) | 1)
        kern = np.zeros((k, k), np.float32); kern[k // 2] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(r.uniform(0, 180)), 1.0)
        kern = cv2.warpAffine(kern, rot, (k, k)); kern /= kern.sum()
        return cv2.filter2D(img, -1, kern)
    if name == "jpeg":
        q = [30, 20, 15, 10, 5][sev - 1]
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if name == "gaussian_noise":
        sd = [8, 12, 18, 26, 38][sev - 1]
        return np.clip(img + r.normal(0, sd, img.shape), 0, 255).astype(np.uint8)
    if name == "low_light":
        # gamma darkening + shot noise, approximating under-exposure
        g = [1.5, 2.0, 2.5, 3.0, 3.5][sev - 1]
        x = (img / 255.0) ** g
        x = r.poisson(x * [60, 40, 25, 15, 10][sev - 1]) / [60, 40, 25, 15, 10][sev - 1]
        return np.clip(x * 255, 0, 255).astype(np.uint8)
    if name == "shadow":
        # random soft-edged polygon shadows darkening a region of the image
        mask = np.zeros((h, w), np.float32)
        for _ in range([1, 1, 2, 2, 3][sev - 1]):
            pts = np.stack([r.uniform(0, w, 5), r.uniform(0, h, 5)], 1).astype(np.int32)
            cv2.fillPoly(mask, [cv2.convexHull(pts)], 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.02 * max(h, w) + 1)
        dark = [0.75, 0.6, 0.5, 0.4, 0.3][sev - 1]
        return np.clip(img * (1 - mask[..., None] * (1 - dark)), 0, 255).astype(np.uint8)
    if name == "occlusion":
        # random grey rectangles covering a fixed fraction of the image (GT unchanged: occluded lesions count as missed)
        out = img.copy()
        frac = [0.05, 0.1, 0.15, 0.2, 0.3][sev - 1]
        n = 4
        for _ in range(n):
            a = frac * h * w / n
            rw = int(np.sqrt(a * r.uniform(0.5, 2.0))); rh = int(a / max(rw, 1))
            x0 = int(r.uniform(0, max(1, w - rw))); y0 = int(r.uniform(0, max(1, h - rh)))
            out[y0:y0 + rh, x0:x0 + rw] = 128
        return out
    if name == "downscale":
        f = [0.5, 0.35, 0.25, 0.18, 0.125][sev - 1]
        small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(name)
