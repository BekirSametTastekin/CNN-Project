# Teknik Detaylar

## Dosya yapısı

| Dosya | Görevi |
|---|---|
| `src/model.py` | CNN mimarisi; `num_classes` ile çıkış sayısı seçilir |
| `src/dataset.py` | İlk sürümün ikili veri kümesi |
| `src/train.py`, `app.py` | İlk sürümün eğitimi ve arayüzü |
| `src/train_10.py`, `app_10.py` | İkinci sürümün eğitimi ve arayüzü |
| `src/utils.py` | İlk sürümün grafikleri ve ölçümleri |
| `models/` | Eğitilmiş ağırlıklar |

## Veri seti: Fashion-MNIST

| | İlk sürüm | İkinci sürüm |
|---|---|---|
| Eğitim / doğrulama / test | 10.200 / 1.800 / 2.000 | 54.000 / 6.000 / 10.000 |
| Sınıf | Çanta / değil (yarı yarıya) | 10 sınıf |
| Veri artırma | Çevirme, döndürme, kaydırma, ölçekleme | Yok |

## Ön işleme (uygulama)

1. Şeffaf alanlar beyazla birleştirilir, görsel griye çevrilir.
2. Zemin açık renkse negatif alınır.
3. Nesne kırpılır ve %15 payla kareye ortalanır.
4. Kontrast gerilir, 32×32’ye getirilir ve [-1, 1] aralığına normalize edilir.

## Model

Giriş 1×32×32 → 3 blok (Conv 3×3, BatchNorm, ReLU, MaxPool; 16, 32, 64 filtre) → 1024 → 128 (ReLU, Dropout 0,4) → çıkış.

| | İlk sürüm | İkinci sürüm |
|---|---|---|
| Çıkış | 1 (sigmoid) | 10 (softmax) |
| Kayıp | BCEWithLogitsLoss | CrossEntropyLoss |
| Parametre | 154.849 | 156.010 |

Eğitim: 10 epoch, grup boyutu 64, Adam (0,001; weight decay 0,0001). Doğrulama doğruluğu en yüksek model kaydedilir.

## Kütüphaneler

PyTorch ve torchvision (model, veri), Pillow ve NumPy (görüntü işleme), Streamlit (arayüz), Matplotlib, seaborn ve scikit-learn (grafik ve ölçümler).
