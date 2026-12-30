import torch
import torch.nn as nn

class BagClassifierCNN(nn.Module):
    """
    Sayısal Görüntü İşleme Projesi - Tek Kanallı (Grayscale) CNN Mimarisi.
    use_regularization=True  -> BatchNorm + Dropout aktif (İyileştirilmiş Model)
    use_regularization=False -> Sadece CONV + RELU + POOL + FC (Temel/Baseline Model)
    """
    def __init__(self, use_regularization=True, dropout_rate=0.4, num_classes=1):
        super(BagClassifierCNN, self).__init__()
        self.use_regularization = use_regularization

        # --- 1. EVRİŞİM BLOĞU (Düşük Seviyeli Öznitelikler: Kenarlar ve Gradyanlar) ---
        # Giriş: (Batch, 1, 32, 32) -> Çıkış: (Batch, 16, 16, 16)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if use_regularization else nn.Identity()
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- 2. EVRİŞİM BLOĞU (Orta Seviyeli Öznitelikler: Köşeler, Çanta Kulpu/Sapı) ---
        # Giriş: (Batch, 16, 16, 16) -> Çıkış: (Batch, 32, 8, 8)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32) if use_regularization else nn.Identity()
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- 3. EVRİŞİM BLOĞU (Yüksek Seviyeli Öznitelikler: Nesne Silüeti) ---
        # Giriş: (Batch, 32, 8, 8) -> Çıkış: (Batch, 64, 4, 4)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64) if use_regularization else nn.Identity()
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- SINIFLANDIRMA (TAM BAĞLANTILI / FC) KATMANLARI ---
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 4 * 4, 128)  # 1024 -> 128
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate) if use_regularization else nn.Identity()
        self.fc2 = nn.Linear(128, num_classes)  # 1: çanta/değil, 10: Fashion-MNIST sınıfları

    def forward(self, x):
        # Öznitelik Çıkarımı (Feature Extraction)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))

        # Sınıflandırma (Classification)
        x = self.flatten(x)
        x = self.relu_fc(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits

    def get_feature_maps(self, x):
        """
        GitHub Sunumu ve Canlı Arayüz İçin:
        Görüntünün 1. ve 2. Evrişim (CONV) katmanlarından geçerken nasıl filtrelendiğini
        (kenar ve doku haritalarını) döndürür.
        """
        with torch.no_grad():
            fmap1 = self.relu1(self.bn1(self.conv1(x)))
            pooled1 = self.pool1(fmap1)
            fmap2 = self.relu2(self.bn2(self.conv2(pooled1)))
        return fmap1, fmap2


def count_parameters(model):
    """Modeldeki toplam eğitilebilir parametre sayısını hesaplar."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Donanım (GPU / CPU) kontrolü
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BİLGİ] Test Aygıtı: {device}")

    # Modeli oluştur ve ekran kartına (CUDA) gönder
    model = BagClassifierCNN(use_regularization=True).to(device)
    print(model)
    print("-" * 55)
    print(f"Toplam Eğitilebilir Parametre Sayısı: {count_parameters(model):,}")

    # Sahte (Dummy) bir 32x32 siyah-beyaz görüntü tensörü ile boyut kontrolü (Forward Pass Testi)
    dummy_input = torch.randn(4, 1, 32, 32).to(device)
    output = model(dummy_input)
    fmap1, fmap2 = model.get_feature_maps(dummy_input)

    print(f"Giriş Tensör Boyutu           : {dummy_input.shape}")
    print(f"1. Katman Feature Map Boyutu  : {fmap1.shape} (16 filtre, 32x32)")
    print(f"2. Katman Feature Map Boyutu  : {fmap2.shape} (32 filtre, 16x16)")
    print(f"Model Çıkış (Logits) Boyutu   : {output.shape} (4 örnek için 1'er karar skoru)")
    print("-" * 55)
    print("[BAŞARILI] CNN mimarisi ve GPU tensör akışı kusursuz çalışıyor!")