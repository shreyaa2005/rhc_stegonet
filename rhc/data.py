"""RHC-StegoNet research prototype."""
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .image_ops import load_image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class CoverDataset(Dataset):
    """Cover images. With random_crop=True each item is a random native-resolution
    crop (plus flip / mild rescale), and the dataset is virtually repeated `repeat`
    times, which gives far more variety from a small image folder."""
    def __init__(self, root, size=256, random_crop=False, repeat=1):
        self.root = Path(root)
        self.files = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in EXTENSIONS)
        self.size, self.random_crop, self.repeat = size, random_crop, repeat
        if not self.files:
            raise RuntimeError(f"No images found in {self.root}. Add JPG/PNG images to the cover folder.")
        self._cache = {}

    def __len__(self):
        return len(self.files) * (self.repeat if self.random_crop else 1)

    def _crop(self, path):
        if path not in self._cache:
            self._cache[path] = Image.open(path).convert("RGB")
        img = self._cache[path]
        s = self.size
        scale = random.uniform(0.6, 1.2)
        if min(img.size) * scale < s:
            scale = s / min(img.size)
        if scale != 1.0:
            img = img.resize((max(s, int(img.width * scale)), max(s, int(img.height * scale))), Image.Resampling.BILINEAR)
        x, y = random.randint(0, img.width - s), random.randint(0, img.height - s)
        img = img.crop((x, y, x + s, y + s))
        if random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1)

    def __getitem__(self, idx):
        if self.random_crop:
            return self._crop(self.files[idx % len(self.files)])
        return load_image(self.files[idx], self.size)
