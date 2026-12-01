# RHC-StegoNet — working research prototype

A PyTorch implementation inspired by the attached proposal: **Robust High-Capacity Steganography Network**. It includes a dense encoder/decoder, a compact DenseASPP block, luminance-channel embedding, a residual critic, capacity/robust training modes, and PSNR/SSIM/bit-accuracy tracking.

> Research note: this is an implementable baseline, not a reproduction of the reported HCISNet/SteganoGAN scores. The JPEG operation is a differentiable quantization approximation, not a standards-compliant JPEG codec. Robustness and security claims must be verified experimentally.

## 0. Quick start (web UI)

```bash
pip install -r requirements.txt
streamlit run app.py
```

- **Hide message** tab: upload a cover image, type the message (optional password) -> download `stego.png`.
- **Reveal message** tab: upload `stego.png` -> the secret message appears.

`outputs/rhc_stegonet.pt` is a ready checkpoint (depth 1, width 16, 128 px tiles, trained with `--mode capacity`
on the bundled sample images). The UI uses `rhc/codec.py`, which adds a length header, CRC32 check, optional password
(XOR keystream; light protection, not audited cryptography), repetition coding and tiling so any image size works.
Capacity is ~120 bytes for a 128 px image and grows to ~250 bytes for larger images.
Share the stego image as a **PNG file**; JPEG recompression or resizing can destroy the message.
Retrain on your own photos for better quality:
`python train.py --data data/covers --epochs 25 --batch-size 8 --size 128 --depth 1 --width 16 --lr 3e-4 --mode capacity`

## 1. Requirements

- Python 3.10+
- PyTorch 2.2+ (CPU works for smoke tests; GPU is recommended for training)
- Pillow and NumPy

## 2. Setup

```bash
# Windows PowerShell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py` is unavailable, use `python` instead. For a CUDA GPU, install the PyTorch build appropriate for your CUDA version from https://pytorch.org/get-started/locally/ before installing the remaining requirements.

## 3. Add training images

Place ordinary JPG/PNG images in `data/covers/` (subfolders are also scanned). Use a reasonably diverse set. The script deliberately does not download datasets automatically.

## 4. Train

Start small to verify your environment:

```bash
python train.py --data data/covers --epochs 2 --batch-size 2 --size 64 --depth 1 --width 8 --mode capacity
```

Then run a longer experiment, for example:

```bash
python train.py --data data/covers --epochs 50 --batch-size 4 --size 128 --depth 2 --width 16 --mode robust
```

Modes:
- `capacity`: no synthetic distortion in the decoder path.
- `robust`: randomly applies blur, cropout, dropout, or a differentiable JPEG-like quantization approximation.

Outputs are saved to `outputs/rhc_stegonet.pt` and `outputs/rhc_stegonet.json`.

## 5. Encode a text message

After training, run:

```bash
python stego.py encode --checkpoint outputs/rhc_stegonet.pt --cover data/covers/example.jpg --message "Hello from RHC-StegoNet" --out outputs/stego.png
```

The message is converted to UTF-8 bits and padded to the fixed tensor size. The CLI refuses messages longer than the nominal payload tensor. **This is a research demo:** because there is no error-correction code, message-length header, or cryptographic encryption, extraction is not guaranteed to recover the original text. Train and validate the model before relying on it.

## 6. Run a round-trip diagnostic

```bash
python stego.py roundtrip --checkpoint outputs/rhc_stegonet.pt --cover data/covers/example.jpg --message "test" --out outputs/stego.png
```

This reports bit accuracy and recovered bytes. An untrained or undertrained model will not reliably recover the message.

## 7. Decode a stego image to bits

```bash
python stego.py decode --checkpoint outputs/rhc_stegonet.pt --stego outputs/stego.png --bits-out outputs/recovered_bits.txt
```

The output is a bit string. Since this prototype does not store the original message length, use the known length from the sender to trim padding and convert bytes. The stego image should be transferred losslessly (PNG); lossy platform recompression may corrupt the payload.

## Project structure

```text
rhc_stegonet/
├── data/covers/          # Add training and cover images here
├── outputs/              # Checkpoints, generated images, metrics
├── rhc/
│   ├── data.py            # Image-folder dataset
│   ├── image_ops.py       # Luminance, image loading, noise simulation
│   ├── metrics.py         # PSNR, SSIM approximation, bit accuracy
│   └── model.py           # Encoder, decoder, DenseASPP, residual critic
├── train.py               # Training loop
├── stego.py               # Encode, decode, round-trip test
└── requirements.txt
```

## Important limitations

1. Training on a tiny image set is only a smoke test; it will not establish research performance.
2. The prototype uses a compact SSIM approximation and does not include a pre-trained VGG perceptual loss, Reed–Solomon error correction, or a full steganalysis benchmark.
3. The critic uses weight clipping as a simple WGAN-style baseline; this is not a complete security guarantee.
4. PSNR, SSIM, bit accuracy and AUC must be measured on held-out images and compared under identical settings before making claims in a report.
5. Do not use this prototype to conceal sensitive data without separately adding encryption, authentication, and a validated recovery pipeline.
