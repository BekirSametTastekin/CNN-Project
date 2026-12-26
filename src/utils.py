import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score

def plot_training_curves(history, save_path="./assets/training_curves.png"):
    """Eğitim ve Doğrulama Kayıp (Loss) / Doğruluk (Accuracy) eğrilerini çizer ve kaydeder."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Kayıp (Loss) Grafiği
    ax1.plot(epochs, history["train_loss"], "o-", label="Eğitim Kaybı (Train Loss)", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "s--", label="Doğrulama Kaybı (Val Loss)", color="#ff7f0e", linewidth=2)
    ax1.set_title("Epoch Bazlı Kayıp (Loss) Değişimi", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # 2. Doğruluk (Accuracy) Grafiği
    ax2.plot(epochs, history["train_acc"], "o-", label="Eğitim Doğruluğu (Train Acc)", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "s--", label="Doğrulama Doğruluğu (Val Acc)", color="#d62728", linewidth=2)
    ax2.set_title("Epoch Bazlı Doğruluk (Accuracy) Değişimi", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[BİLGİ] Öğrenme eğrileri kaydedildi: {save_path}")


def evaluate_and_plot_cm(model, test_loader, device, save_path="./assets/confusion_matrix.png"):
    """Test veri seti üzerinde modeli değerlendirir ve Karmaşıklık Matrisini (Confusion Matrix) kaydeder."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs >= 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Metriklerin Hesaplanması
    acc = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds) * 100
    rec = recall_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds) * 100
    kappa = cohen_kappa_score(all_labels, all_preds)

    print("\n" + "=" * 55)
    print("             TEST SETİ NİHAİ PERFORMANS RAPORU")
    print("=" * 55)
    print(f"Genel Doğruluk (Accuracy) : %{acc:.2f}")
    print(f"Kesinlik (Precision)      : %{prec:.2f}")
    print(f"Duyarlılık (Recall)       : %{rec:.2f}")
    print(f"F1-Skoru (F1-Score)       : %{f1:.2f}")
    print(f"Cohen's Kappa Skoru       : {kappa:.4f}")
    print("-" * 55)
    print(classification_report(all_labels, all_preds, target_names=["Çanta Değil (0)", "Çanta (1)"]))

    # Karmaşıklık Matrisi Çizimi
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Tahmin: Çanta Değil (0)", "Tahmin: Çanta (1)"],
        yticklabels=["Gerçek: Çanta Değil (0)", "Gerçek: Çanta (1)"],
        annot_kws={"size": 13, "weight": "bold"}
    )
    plt.title(f"Test Seti Karmaşıklık Matrisi (Acc: %{acc:.2f})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[BİLGİ] Karmaşıklık matrisi kaydedildi: {save_path}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "kappa": kappa}


def save_feature_maps_and_kernels(model, test_loader, device,
                                  fmap_path="./assets/feature_maps.png",
                                  kernel_path="./assets/conv1_kernels.png"):
    """
    Sayısal Görüntü İşleme Analizi:
    1. İlk katmandaki 16 adet 3x3 filtre ağırlıklarını (Kernels) görselleştirir.
    2. Örnek bir Çanta görüntüsünün 1. Evrişim katmanından çıktığında oluşan 16 Öznitelik Haritasını kaydeder.
    """
    os.makedirs(os.path.dirname(fmap_path), exist_ok=True)
    model.eval()

    # 1. İlk Katman 3x3 Çekirdek (Kernel) Ağırlıklarını Kaydet
    kernels = model.conv1.weight.detach().cpu().numpy()  # Boyut: (16, 1, 3, 3)
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    fig.suptitle("1. Evrişim Katmanı (CONV1) Öğrenilen 3x3 Filtre Çekirdekleri (Kernels)", fontsize=12, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        ax.imshow(kernels[i, 0], cmap="coolwarm")
        ax.set_title(f"Filtre #{i+1}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(kernel_path, dpi=150)
    plt.close()
    print(f"[BİLGİ] 3x3 Filtre ağırlıkları kaydedildi: {kernel_path}")

    # 2. Test Setinden Bir 'Çanta (1)' Örneği Bul ve Öznitelik Haritalarını (Feature Maps) Çıkar
    images, labels = next(iter(test_loader))
    bag_idx = (labels == 1.0).nonzero(as_tuple=True)[0][0].item()
    sample_img = images[bag_idx:bag_idx+1].to(device)  # Boyut: (1, 1, 32, 32)

    fmap1, _ = model.get_feature_maps(sample_img)
    fmap1 = fmap1.squeeze(0).cpu().numpy()  # Boyut: (16, 32, 32)
    orig_img = sample_img.squeeze().cpu().numpy() * 0.5 + 0.5

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle("Sayısal Görüntü İşleme Analizi: Orijinal Görüntü ve 1. Katman Öznitelik Haritaları (Feature Maps)",
                 fontsize=13, fontweight="bold")

    # Sol tarafa orijinal çanta görüntüsünü koy
    ax_orig = plt.subplot2grid((2, 9), (0, 0), rowspan=2, colspan=1)
    ax_orig.imshow(orig_img, cmap="gray")
    ax_orig.set_title("Giriş (32x32)\nÇanta", fontweight="bold", color="green")
    ax_orig.axis("off")

    # Sağ tarafa 16 adet filtrelenmiş öznitelik haritasını diz
    for i in range(16):
        row = i // 8
        col = (i % 8) + 1
        ax = plt.subplot2grid((2, 9), (row, col))
        ax.imshow(fmap1[i], cmap="viridis")
        ax.set_title(f"Harita #{i+1}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(fmap_path, dpi=150)
    plt.close()
    print(f"[BİLGİ] Öznitelik haritaları (Feature Maps) kaydedildi: {fmap_path}")