import random
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter


def rgb_to_y(rgb):
    # RGB tensor in [0,1], returns BT.601-style luminance in [0,1].
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def replace_luminance(rgb, new_y):
    old_y = rgb_to_y(rgb)
    delta = new_y - old_y
    # Preserve chroma approximately by adding the luminance residual equally to RGB.
    return (rgb + delta.repeat(1, 3, 1, 1)).clamp(0, 1)


def distort_y(y, mode="random"):
    if mode == "identity":
        return y
    if mode == "random":
        mode = random.choice(["blur", "cropout", "dropout", "jpeg"])
    if mode == "blur":
        return F.avg_pool2d(y, 3, stride=1, padding=1).clamp(0, 1)
    if mode == "cropout":
        out = y.clone()
        _, _, h, w = out.shape
        rh, rw = max(1, int(h * random.uniform(0.05, 0.18))), max(1, int(w * random.uniform(0.05, 0.18)))
        top, left = random.randrange(max(1, h-rh+1)), random.randrange(max(1, w-rw+1))
        out[:, :, top:top+rh, left:left+rw] = 0.5
        return out
    if mode == "dropout":
        mask = (torch.rand_like(y) > 0.03).to(y.dtype)
        return y * mask + 0.5 * (1-mask)
    if mode == "jpeg":
        # Differentiable JPEG-like approximation: quantize then use a straight-through estimator.
        quantized = torch.round(y * 64.0) / 64.0
        return y + (quantized - y).detach()
    raise ValueError(f"Unknown distortion: {mode}")


def load_image(path, size):
    image = Image.open(path).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size))
    left, top = (size-image.width)//2, (size-image.height)//2
    canvas.paste(image, (left, top))
    import numpy as np
    arr = np.asarray(canvas, dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)
