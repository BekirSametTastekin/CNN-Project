# CNN ile Çanta ve Kıyafet Tanıma

Yüklenen veya kameradan çekilen görseldeki nesneyi tanıyan, PyTorch ve Streamlit ile geliştirilmiş Sayısal Görüntü İşleme projesi.

| Sürüm | Arayüz | Sonuç | Test doğruluğu |
|---|---|---|---|
| İlk sürüm | `app.py` | Çanta / çanta değil | %99,10 (2.000 görsel) |
| İkinci sürüm | `app_10.py` | 10 sınıf, ilk 3 tahmin, kamera | %91,71 (10.000 görsel) |

## Kurulum

Python 3.11 veya 3.12 gerekir. Komutlar Windows PowerShell içindir.

```
git clone https://github.com/BekirSametTastekin/CNN-Project.git
cd CNN-Project
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Uyumlu bir NVIDIA ekran kartı varsa önce:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Ardından:

```
pip install -r requirements.txt
```

## Çalıştırma

```
streamlit run app_10.py    # ikinci sürüm
streamlit run app.py       # ilk sürüm
```

Eğitilmiş modeller `models/` klasöründedir. Yeniden eğitmek isterseniz:

```
python src/train_10.py     # ikinci sürüm
python src/train.py        # ilk sürüm
```

## Kullanım

1. “Dosya yükle” veya “Kamera” seçin (kamera yalnızca ikinci sürümde).
2. PNG, JPG, JPEG veya WEBP görsel yükleyin ya da fotoğraf çekin.
3. Sonucu ve modele giren ön işlenmiş görseli inceleyin.

En iyi sonuç için tek nesne, düz ve açık zemin, iyi ışık kullanın.

## Sorun giderme

| Sorun | Çözüm |
|---|---|
| `streamlit is not recognized` | `.venv\Scripts\activate` ile ortamı etkinleştirin |
| `running scripts is disabled` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| Model dosyası bulunamadı | İlgili eğitim dosyasını çalıştırın |

## Bilinen sınırlar

- Model yalnızca öğrendiği sınıfları bilir.
- İkinci sürüm nesnenin yönüne duyarlıdır; bazı ayakkabı fotoğrafları “çanta” çıkabilir.
- Karışık arka plan ve gölge doğruluğu düşürür.

## Belgeler

- [Teknik detaylar](docs/TEKNIK_DETAYLAR.md)
- [Proje raporu](docs/CNN_Proje_Raporu.pdf)

## Hazırlayanlar

Bekir Samet Taşketin, Berat Dölek

**Dersin sorumlusu:** Doç. Dr. Ahmet Saygılı
