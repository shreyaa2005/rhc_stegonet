"""RHC-StegoNet web UI.  Run:  streamlit run app.py"""
import io
from pathlib import Path
import streamlit as st
import torch
from PIL import Image, ImageOps
from rhc.codec import embed, extract, max_message_bytes, StegoError
from rhc.metrics import psnr
from stego import load_models
import numpy as np

CKPT = Path(__file__).parent / "outputs" / "rhc_stegonet.pt"
MAX_SIDE = 1536  # keep processing time reasonable

st.set_page_config(page_title="RHC-StegoNet", page_icon="🖼️", layout="centered")


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    if not CKPT.exists():
        return None
    enc, dec, ckpt = load_models(CKPT, "cpu")
    return enc, dec, ckpt["size"], ckpt["depth"]


def open_image(file):
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        st.info(f"Large image resized to {img.width}×{img.height} for processing.")
    return img


st.title("🖼️ RHC-StegoNet")
st.caption("Hide a secret message inside an image, then reveal it from the stego image.")

model = get_model()
if model is None:
    st.error(f"No trained checkpoint found at `{CKPT}`. Run `python train.py` first (see README).")
    st.stop()
enc, dec, size, depth = model

hide, reveal = st.tabs(["🔒 Hide message", "🔓 Reveal message"])

with hide:
    cover_file = st.file_uploader("1. Upload a cover image", type=["png", "jpg", "jpeg", "bmp", "webp"], key="cover")
    limit = 120
    if cover_file:
        _im = Image.open(cover_file); w, h = _im.size
        scale = min(1.0, MAX_SIDE / max(w, h))
        limit = max_message_bytes(int(h * scale), int(w * scale), size, depth)
        cover_file.seek(0)
    message = st.text_area("2. Secret message", height=120, placeholder="Type your secret message…")
    nbytes = len(message.encode("utf-8"))
    st.caption(f"{nbytes} / {limit} bytes" + ("  — too long for this image" if nbytes > limit else "") + "  (larger images hold longer messages)")
    pw = st.text_input("Password (optional)", type="password", key="pw_hide")
    if st.button("Create stego image", type="primary", disabled=not (cover_file and message)):
        try:
            cover = open_image(cover_file)
            with st.spinner("Embedding…"):
                stego = embed(enc, cover, message, size, depth, pw)
            # Verify immediately on the exact bytes the user will download.
            buf = io.BytesIO(); stego.save(buf, format="PNG"); png = buf.getvalue()
            check = extract(dec, Image.open(io.BytesIO(png)), size, depth, pw)
            ok = check == message
            st.session_state["result"] = dict(png=png, cover=cover, stego=stego, ok=ok)
        except StegoError as e:
            st.session_state.pop("result", None); st.error(str(e))
    res = st.session_state.get("result")
    if res:
        c1, c2 = st.columns(2)
        c1.image(res["cover"], caption="Original", use_container_width=True)
        c2.image(res["stego"], caption="Stego image", use_container_width=True)
        p = psnr(torch.from_numpy(np.asarray(res["cover"], dtype=np.float32) / 255),
                 torch.from_numpy(np.asarray(res["stego"], dtype=np.float32) / 255))
        if res["ok"]:
            st.success(f"Message embedded and verified. PSNR vs original: {p:.1f} dB")
        else:
            st.warning(f"Embedded, but self-check could not recover the message (PSNR {p:.1f} dB). Try a shorter message.")
        st.download_button("⬇️ Download stego image (PNG)", res["png"], file_name="stego.png", mime="image/png")
        st.caption("Share the PNG as a file/document. Messaging apps that recompress images (JPEG) will destroy the message.")

with reveal:
    stego_file = st.file_uploader("Upload a stego image", type=["png", "bmp", "webp", "jpg", "jpeg"], key="stego")
    pw2 = st.text_input("Password (if one was used)", type="password", key="pw_reveal")
    if st.button("Reveal message", type="primary", disabled=not stego_file):
        img = ImageOps.exif_transpose(Image.open(stego_file)).convert("RGB")
        st.image(img, caption="Uploaded image", width=300)
        try:
            with st.spinner("Decoding…"):
                text = extract(dec, img, size, depth, pw2)
            st.success("Hidden message found:")
            st.code(text, language=None, wrap_lines=True)
        except StegoError as e:
            st.error(str(e))
