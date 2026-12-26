import os
import torch
import base64
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms
import streamlit as st

from src.model import BagClassifierCNN

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="CNN Çanta Tanıma Demo",
    layout="centered"
)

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
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        .block-container {{
            background-color: rgba(18, 20, 26, 0.80);
            padding: 2.5rem;
            border-radius: 16px;
            margin-top: 2rem;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55);
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("assets/app_bg.jpeg")

def make_square_preview(pil_img, size=300):
    img = pil_img.convert("RGBA")
    # Şeffaf kenar boşlukları varsa kırp
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    # Oranı bozmadan kare tuvalin içine sığdır ve ortala
    img.thumbnail((size - 20, size - 20), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = ((size - img.width) // 2, (size - img.height) // 2)
    canvas.paste(img, offset, img)
    return canvas

# --- MODELİ YÜKLEME (ÖNBELLEKLİ) ---
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BagClassifierCNN(use_regularization=True)
    model_path = "./models/best_model.pth"

    if not os.path.exists(model_path):
        st.error(f"Model dosyası bulunamadı: `{model_path}`. Önce `python src/train.py` çalıştırın.")
        st.stop()

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model, device


# --- AKILLI ÖN İŞLEME (İNTERNET GÖRSELLERİ + FASHION-MNIST UYUMLU) ---
def preprocess_image(pil_img):
    # 1. Şeffaf PNG (RGBA / P) ise şeffaf alanları düz beyaz zeminle birleştir
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(white_bg, rgba).convert("RGB")

    # 2. Tek kanallı gri tonlamaya (Grayscale) çevir
    gray = pil_img.convert("L")
    img_np = np.array(gray)

    # 3. Köşe parlaklığına göre otomatik arka plan ters çevirme (Invert)
    # Model siyah arka plan (0) üzerine parlak nesne ile eğitildi
    h, w = img_np.shape
    pad = max(1, min(h, w) // 20)
    corners = np.concatenate([
        img_np[:pad, :pad].ravel(),
        img_np[:pad, -pad:].ravel(),
        img_np[-pad:, :pad].ravel(),
        img_np[-pad:, -pad:].ravel()
    ])
    auto_inverted = False
    if np.median(corners) > 127:
        gray = ImageOps.invert(gray)
        img_np = np.array(gray)
        auto_inverted = True

    # 4. Arka plan gürültüsünü temizle, nesneyi sıkı kırp ve kareye ortala
    mask = img_np > 20
    if np.any(mask):
        ys, xs = np.where(mask)
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        cropped = img_np[y_min:y_max + 1, x_min:x_max + 1]

        ch, cw = cropped.shape
        side = int(max(ch, cw) * 1.15)  # %15 kenar boşluğu
        square = np.zeros((side, side), dtype=np.uint8)
        y_off = (side - ch) // 2
        x_off = (side - cw) // 2
        square[y_off:y_off + ch, x_off:x_off + cw] = cropped
        img_np = square

    # 5. Kontrast germe (Silüeti netleştirme)
    max_val = img_np.max()
    if max_val > 0:
        img_np = np.clip((img_np.astype(np.float32) / max_val) * 255.0, 0, 255).astype(np.uint8)

    # 6. 32x32 boyutlandırma ve [-1, 1] normalizasyonu
    processed_pil = Image.fromarray(img_np).resize((32, 32), Image.Resampling.LANCZOS)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    tensor_img = transform(processed_pil).unsqueeze(0)  # (1, 1, 32, 32)

    return processed_pil, tensor_img, auto_inverted


# --- ARAYÜZ ---
model, device = load_model()

st.title("CNN Çanta Tanıma Demo")

uploaded_file = st.file_uploader(
    "Bir görsel sürükleyip bırakın veya seçin (PNG, JPG, JPEG, WEBP)",
    type=["png", "jpg", "jpeg", "webp"]
)

if uploaded_file is not None:
    input_img = Image.open(uploaded_file)
    processed_pil, input_tensor, auto_inverted = preprocess_image(input_img)

    with torch.no_grad():
        logits = model(input_tensor.to(device))
        prob = torch.sigmoid(logits).item()

    is_bag = prob >= 0.5
    confidence = prob * 100 if is_bag else (1.0 - prob) * 100

    st.divider()

    col1, col2 = st.columns(2, vertical_alignment="center")

    with col1:
        st.image(make_square_preview(input_img), caption="Yüklenen Görsel", use_container_width=True)

    with col2:
        st.image(processed_pil, caption= "Ön İşlemeli Giriş", use_container_width=True)

    st.divider()

    if is_bag:
        st.success(f"###  ÇANTA (Güven: %{confidence:.2f})")
    else:
        st.error(f"###  ÇANTA DEĞİL (Güven: %{confidence:.2f})")

    st.progress(int(round(confidence)))
    st.caption(
        f"Sigmoid Olasılığı: `{prob:.4f}` (Eşik: `0.50`) | "
        f"Otomatik Arka Plan Ters Çevirme: `{'Açık' if auto_inverted else 'Kapalı'}`"
    )