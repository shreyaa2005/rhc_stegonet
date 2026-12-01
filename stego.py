import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from rhc.model import Encoder, Decoder
from rhc.image_ops import load_image, rgb_to_y, replace_luminance
from rhc.metrics import psnr, bit_accuracy


def tensor_to_pil(t):
    arr = (t.detach().cpu().clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def load_models(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    enc = Encoder(ckpt["depth"], ckpt["width"]).to(device)
    dec = Decoder(ckpt["depth"], ckpt["width"]).to(device)
    enc.load_state_dict(ckpt["encoder"]); dec.load_state_dict(ckpt["decoder"])
    enc.eval(); dec.eval()
    return enc, dec, ckpt


def main():
    p = argparse.ArgumentParser(description="Encode/decode images with a trained RHC-StegoNet checkpoint")
    p.add_argument("action", choices=["encode", "decode", "roundtrip"])
    p.add_argument("--checkpoint", default="outputs/rhc_stegonet.pt")
    p.add_argument("--cover", help="Cover image for encode/roundtrip")
    p.add_argument("--stego", help="Stego image for decode")
    p.add_argument("--message", help="Text message to encode; UTF-8")
    p.add_argument("--out", default="outputs/stego.png")
    p.add_argument("--bits-out", default="outputs/recovered_bits.txt")
    p.add_argument("--size", type=int, default=None)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, dec, ckpt = load_models(args.checkpoint, device)
    size, depth = args.size or ckpt["size"], ckpt["depth"]

    if args.action in ("encode", "roundtrip"):
        if not args.cover or args.message is None:
            p.error("encode/roundtrip requires --cover and --message")
        cover = load_image(args.cover, size).unsqueeze(0).to(device)
        raw = args.message.encode("utf-8")
        bit_string = ''.join(f'{byte:08b}' for byte in raw)
        capacity = depth * size * size
        if len(bit_string) > capacity:
            p.error(f"Message too long: {len(bit_string)} bits, capacity is {capacity}. Use a shorter message, larger image, or greater depth.")
        bit_string = bit_string.ljust(capacity, '0')
        bits = torch.tensor([int(x) for x in bit_string], dtype=torch.float32, device=device).view(1, depth, size, size)
        with torch.no_grad():
            stego_y = enc(rgb_to_y(cover), bits).clamp(0, 1)
            stego = replace_luminance(cover, stego_y)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        tensor_to_pil(stego).save(args.out)
        print(f"Saved stego image: {args.out}")
        print(f"Raw message size: {len(raw)} bytes; nominal tensor capacity: {capacity} bits")
        if args.action == "roundtrip":
            with torch.no_grad():
                logits = dec(rgb_to_y(stego))
                recovered = (torch.sigmoid(logits) >= 0.5).float()
            acc = bit_accuracy(logits, bits)
            outbits = ''.join(str(int(v)) for v in recovered.flatten().cpu().tolist())[:len(raw)*8]
            outbytes = bytes(int(outbits[i:i+8], 2) for i in range(0, len(outbits), 8))
            print(f"Round-trip bit accuracy: {acc:.4f}")
            print(f"Recovered bytes (may be incorrect before successful training): {outbytes!r}")
    else:
        if not args.stego:
            p.error("decode requires --stego")
        image = load_image(args.stego, size).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = dec(rgb_to_y(image))
            recovered = (torch.sigmoid(logits) >= 0.5).float().flatten().cpu().tolist()
        bit_string = ''.join(str(int(x)) for x in recovered)
        Path(args.bits_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.bits_out).write_text(bit_string)
        print(f"Saved recovered bit string: {args.bits_out}")
        print("Note: decoding text requires a known message length; padding is not self-describing.")

if __name__ == "__main__":
    main()
