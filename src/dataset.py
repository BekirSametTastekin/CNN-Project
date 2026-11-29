import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

class BinaryFashionMNIST(Dataset):
    """
    Çok sınıflı Fashion-MNIST veri setini İkili Sınıflandırma (Binary Classification)
    formatına dönüştüren özel veri sınıfı.
    Hedef Sınıf (8: Bag/Çanta) -> 1 (Pozitif: "Bu bir çantadır")
    Diğer Sınıflar -> 0 (Negatif: "Bu bir çanta değildir")
    """
    def __init__(self, root_dir, train=True, target_class=8, transform=None):
        self.dataset = datasets.FashionMNIST(
            root=root_dir,
            train=train,
            download=True  # İlk çalışmada indirir, sonra çevrimdışı (offline) çalışır
        )
        self.target_class = target_class
        self.transform = transform

        # Veri dengesizliğini (Imbalance) önlemek için pozitif ve negatif örnekleri dengeleyelim
        targets = np.array(self.dataset.targets)
        pos_indices = np.where(targets == target_class)[0]
        neg_indices = np.where(targets != target_class)[0]

        # Pozitif örnek sayısı (6000 adet çanta) kadar rastgele negatif örnek seç (%50 - %50 denge)
        np.random.seed(42)
        sampled_neg_indices = np.random.choice(neg_indices, size=len(pos_indices), replace=False)

        # İndeksleri birleştir ve karıştır
        self.indices = np.concatenate([pos_indices, sampled_neg_indices])
        np.random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, label = self.dataset[real_idx]

        # İkili (Binary) etiket dönüşümü: Çanta ise 1.0, değilse 0.0
        binary_label = 1.0 if label == self.target_class else 0.0

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(binary_label, dtype=torch.float32)


def get_dataloaders(batch_size=64, data_dir="./dataset"):
    """
    Sayısal Görüntü İşleme Ön İşleme (Preprocessing) Adımları:
    1. Resize: 28x28 görüntüyü CNN katmanlarında tam bölünebilmesi için 32x32'ye boyutlandırır.
    2. Data Augmentation (Sadece Eğitimde): Rastgele yatay çevirme ve hafif döndürme.
    3. ToTensor: Piksel değerlerini [0, 255] aralığından [0.0, 1.0] aralığına çeker.
    4. Normalize: Tek kanallı (siyah-beyaz) görüntüyü [-1.0, 1.0] aralığına merkezler.
    """
    train_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Eğitim ve Test kümelerini oluştur (target_class=8 -> Çanta)
    full_train_dataset = BinaryFashionMNIST(root_dir=data_dir, train=True, target_class=8, transform=train_transform)
    test_dataset = BinaryFashionMNIST(root_dir=data_dir, train=False, target_class=8, transform=test_transform)

    # Eğitim verisinin %85'ini Train (10.200), %15'ini Validation (1.800) olarak ayır
    train_size = int(0.85 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def save_sample_grid(data_loader, save_path="./assets/sample_preprocessed.png"):
    """
    GitHub README sunumu için ön işlemeden geçmiş örnek siyah-beyaz görüntüleri kaydeder.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    images, labels = next(iter(data_loader))

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Ön İşlemden Geçmiş Tek Kanallı (Grayscale) Eğitim Örnekleri (32x32)", fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        # Normalizasyonu geri al: [-1, 1] -> [0, 1] görselleştirme için
        img = images[i].squeeze().numpy() * 0.5 + 0.5
        label = int(labels[i].item())

        ax.imshow(img, cmap="gray")
        title = "Çanta (1)" if label == 1 else "Çanta Değil (0)"
        color = "green" if label == 1 else "crimson"
        ax.set_title(title, color=color, fontweight="bold", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[BİLGİ] Sunum görseli başarıyla kaydedildi: {save_path}")


if __name__ == "__main__":
    print("Çanta (Bag) Tespiti için veri seti hazırlanıyor...")
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=64)

    print(f"Eğitim (Train) Örnek Sayısı     : {len(train_loader.dataset)}")
    print(f"Doğrulama (Val) Örnek Sayısı    : {len(val_loader.dataset)}")
    print(f"Test Örnek Sayısı               : {len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))
    print(f"Bir Yığının (Batch) Tensör Boyutu: {images.shape} -> (Batch, Kanal=1, Yükseklik=32, Genişlik=32)")

    # GitHub sunumu için ilk görselimizi üretelim
    save_sample_grid(train_loader)