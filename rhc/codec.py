"""Message framing + tiled embedding/extraction for RHC-StegoNet.

Adds what the raw model lacks: a length header, CRC32 integrity check, optional
password-based XOR encryption, repetition coding (soft-combined across pixels
and across image tiles), and support for images of any size.
"""
import hashlib
import struct
import zlib
import numpy as np
import torch
from PIL import Image
from .image_ops import rgb_to_y, replace_luminance

HEADER = 3   # flag(1) + length(2)
CRC = 4
TARGET_COPIES = 16  # aim for this many total copies of each frame bit (counting all tiles)
MIN_REPEAT = 8      # ...but never fewer than this many copies inside one tile
MAGIC = (0xA5, 0xA6)  # header byte: plain / password-protected


class StegoError(Exception):
    pass


def _keystream(password, n):
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"rhc-stegonet", 50_000)
    return hashlib.shake_256(key).digest(n)


def min_repeat(h, w, size):
    area = max(1e-9, min(h, size) * min(w, size) / size**2) if h <= size and w <= size else (h * w) / size**2
    return max(MIN_REPEAT, int(np.ceil(TARGET_COPIES / area)))


def max_message_bytes(h, w, size, depth):
    """Maximum message length (bytes of UTF-8) for an image of h x w pixels."""
    return max(0, (depth * size * size // min_repeat(h, w, size) - 8 * (HEADER + CRC)) // 8)


def build_frame(message, password=""):
    data = message.encode("utf-8")
    if not data:
        raise StegoError("Message is empty.")
    if len(data) > 0xFFFF:
        raise StegoError("Message too long.")
    crc = struct.pack(">I", zlib.crc32(data))
    if password:
        data = bytes(a ^ b for a, b in zip(data, _keystream(password, len(data))))
    frame = struct.pack(">BH", MAGIC[1] if password else MAGIC[0], len(data)) + data + crc
    return np.unpackbits(np.frombuffer(frame, dtype=np.uint8))


def parse_frame(bits, password=""):
    """bits: 0/1 array (frame bits, possibly longer than needed). Returns the message."""
    raw = np.packbits(bits[: len(bits) // 8 * 8]).tobytes()
    flag, length = struct.unpack(">BH", raw[:HEADER])
    if flag not in MAGIC or length == 0 or HEADER + length + CRC > len(raw):
        raise StegoError("No hidden message found (or the image was modified/recompressed).")
    data = raw[HEADER:HEADER + length]
    crc = raw[HEADER + length:HEADER + length + CRC]
    if flag == MAGIC[1]:
        if not password:
            raise StegoError("This image is password-protected. Enter the password.")
        data = bytes(a ^ b for a, b in zip(data, _keystream(password, length)))
    if struct.pack(">I", zlib.crc32(data)) != crc:
        raise StegoError("Wrong password, or the image was modified/recompressed (use the PNG download, unaltered).")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise StegoError("Decoded bytes are not valid text.")


def _perm(k, n):
    return np.random.default_rng(1000 + k).permutation(n)


def _tiles(rgb, size):
    """rgb: (1,3,H,W) -> padded tensor and grid dims."""
    _, _, h, w = rgb.shape
    ph, pw = (-h) % size, (-w) % size
    if ph or pw:
        mode = "reflect" if h > ph and w > pw else "replicate"
        rgb = torch.nn.functional.pad(rgb, (0, pw, 0, ph), mode=mode)
    return rgb, rgb.shape[2] // size, rgb.shape[3] // size


@torch.no_grad()
def embed(enc, image, message, size, depth, password="", device="cpu"):
    """image: PIL RGB. Returns stego PIL RGB of the same size."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    h, w = rgb.shape[2:]
    n = depth * size * size
    frame = build_frame(message, password)
    limit = max_message_bytes(h, w, size, depth)
    if len(frame) > 8 * (HEADER + CRC) + 8 * limit:
        raise StegoError(f"Message too long for this image: max {limit} bytes (~{limit} English characters). Use a larger image or a shorter message.")
    padded, gh, gw = _tiles(rgb, size)
    out = padded.clone()
    pattern = np.resize(frame, n)  # frame repeated to fill the tile
    for k in range(gh * gw):
        i, j = divmod(k, gw)
        bits = np.empty(n, dtype=np.float32)
        bits[_perm(k, n)] = pattern
        sl = (slice(None), slice(None), slice(i * size, (i + 1) * size), slice(j * size, (j + 1) * size))
        cover = padded[sl].to(device)
        m = torch.from_numpy(bits).view(1, depth, size, size).to(device)
        stego_y = enc(rgb_to_y(cover), m).clamp(0, 1)
        out[sl] = replace_luminance(cover, stego_y).cpu()
    out = out[:, :, :h, :w]
    arr = (out[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr, "RGB")


@torch.no_grad()
def extract(dec, image, size, depth, password="", device="cpu"):
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    n = depth * size * size
    padded, gh, gw = _tiles(rgb, size)
    tile_logits = []
    for k in range(gh * gw):
        i, j = divmod(k, gw)
        sl = (slice(None), slice(None), slice(i * size, (i + 1) * size), slice(j * size, (j + 1) * size))
        logits = dec(rgb_to_y(padded[sl].to(device))).flatten().cpu().numpy()
        tile_logits.append(logits[_perm(k, n)])  # undo permutation -> pattern order
    pattern = np.mean(tile_logits, axis=0)  # soft-combine tiles
    def vote(flen):
        reps = n // flen
        return pattern[: reps * flen].reshape(reps, flen).mean(axis=0)

    # Read the length from the header (soft-voted over the first copies), then verify via CRC.
    # If the header copy is corrupted, scan every plausible length for a CRC-valid frame.
    h, w = rgb.shape[2:]
    hdr = (pattern[: 8 * HEADER] > 0).astype(np.uint8)
    _, length = struct.unpack(">BH", np.packbits(hdr).tobytes())
    candidates = [length] + [L for L in range(1, max_message_bytes(h, w, size, depth) + 1) if L != length]
    first_err = None
    for L in candidates:
        flen = 8 * (HEADER + L + CRC)
        if flen > n:
            continue
        try:
            return parse_frame((vote(flen) > 0).astype(np.uint8), password)
        except StegoError as e:
            if "password" in str(e).lower() and "Wrong" not in str(e):
                raise  # password required
            first_err = first_err or e
    if first_err is not None and "Wrong password" in str(first_err):
        raise first_err
    raise StegoError("No hidden message found, or the image was modified/recompressed (use the original PNG).")
