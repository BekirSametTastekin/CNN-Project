import os
import base64
import numpy as np
import torch
import streamlit as st
from PIL import Image, ImageOps
from torchvision import transforms

from src.model import BagClassifierCNN

# Sıra Fashion-MNIST etiketleriyle aynı olmalı (0-9)
SINIFLAR = ["Tişört / Üst", "Pantolon", "Kazak", "Elbise", "Mont",
            "Sandalet", "Gömlek", "Spor Ayakkabı", "Çanta", "Bot"]

st.set_page_config(page_title="CNN Kıyafet ve Çanta Tanıma Demo", layout="centered")


def set_background(image_path):
    if not os.path.exists(image_path):
        return
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/{mime};base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        header[data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{
            background-color: rgba(18, 20, 26, 0.80);
            padding: 2.5rem;
            border-radius: 16px;
            margin-top: 2rem;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def make_square_preview(pil_img, size=300):
    img = pil_img.convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    img.thumbnail((size - 20, size - 20), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = ((size - img.width) // 2, (size - img.height) // 2)
    canvas.paste(img, offset, img)
    return canvas


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BagClassifierCNN(num_classes=10)
    model_path = "./models/model_10.pth"
    if not os.path.exists(model_path):
        st.error(f"Model dosyası bulunamadı: `{model_path}`. Önce `python src/train_10.py` çalıştırın.")
        st.stop()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model, device


def preprocess_image(pil_img):
    # Şeffaf alanları beyaz zeminle birleştir
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(white_bg, rgba).convert("RGB")

    gray = pil_img.convert("L")
    img_np = np.array(gray)

    # Arka plan açıksa ters çevir (model siyah zeminle eğitildi)
    h, w = img_np.shape
    pad = max(1, min(h, w) // 20)
    corners = np.concatenate([
        img_np[:pad, :pad].ravel(), img_np[:pad, -pad:].ravel(),
        img_np[-pad:, :pad].ravel(), img_np[-pad:, -pad:].ravel(),
    ])
    auto_inverted = False
    if np.median(corners) > 127:
        img_np = np.array(ImageOps.invert(gray))
        auto_inverted = True

    # Nesneyi kırp ve kareye ortala
    mask = img_np > 20
    if np.any(mask):
        ys, xs = np.where(mask)
        cropped = img_np[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = cropped.shape
        side = int(max(ch, cw) * 1.15)
        square = np.zeros((side, side), dtype=np.uint8)
        y_off, x_off = (side - ch) // 2, (side - cw) // 2
        square[y_off:y_off + ch, x_off:x_off + cw] = cropped
        img_np = square

    # Kontrast germe
    max_val = img_np.max()
    if max_val > 0:
        img_np = np.clip(img_np.astype(np.float32) / max_val * 255.0, 0, 255).astype(np.uint8)

    processed_pil = Image.fromarray(img_np).resize((32, 32), Image.Resampling.LANCZOS)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return processed_pil, transform(processed_pil).unsqueeze(0), auto_inverted


set_background("assets/app_bg.jpeg")
model, device = load_model()

st.title("CNN Kıyafet ve Çanta Tanıma Demo")

kaynak = st.radio("Görsel kaynağı", ["Dosya yükle", "Kamera"], horizontal=True)

if kaynak == "Kamera":
    uploaded_file = st.camera_input("Fotoğraf çek")
else:
    uploaded_file = st.file_uploader(
        "Bir görsel sürükleyip bırakın veya seçin (PNG, JPG, JPEG, WEBP)",
        type=["png", "jpg", "jpeg", "webp"],
    )

if uploaded_file is not None:
    input_img = Image.open(uploaded_file)
    processed_pil, input_tensor, auto_inverted = preprocess_image(input_img)

    with torch.no_grad():
        probs = torch.softmax(model(input_tensor.to(device)), dim=1)[0]
    skorlar, idler = probs.topk(3)
    tahmin = SINIFLAR[idler[0].item()]
    confidence = skorlar[0].item() * 100

    st.divider()
    col1, col2 = st.columns(2, vertical_alignment="center")
    with col1:
        st.image(make_square_preview(input_img), caption="Yüklenen Görsel", use_container_width=True)
    with col2:
        st.image(processed_pil, caption="Ön İşlemeli Giriş", use_container_width=True)
    st.divider()

    if tahmin == "Çanta":
        st.success(f"###  ÇANTA (Güven: %{confidence:.2f})")
    else:
        st.error(f"###  ÇANTA DEĞİL: {tahmin} (Güven: %{confidence:.2f})")

    st.progress(int(round(confidence)))
    st.write("**En olası 3 tahmin:**")
    for skor, i in zip(skorlar.tolist(), idler.tolist()):
        st.write(f"- {SINIFLAR[i]}: %{skor * 100:.1f}")
    st.caption(f"Otomatik Arka Plan Ters Çevirme: `{'Açık' if auto_inverted else 'Kapalı'}`")
