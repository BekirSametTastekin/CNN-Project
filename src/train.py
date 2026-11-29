import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim

# Proje ana dizininden çalıştırıldığında src modüllerini bulabilmesi için
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import get_dataloaders, save_sample_grid
from src.model import BagClassifierCNN, count_parameters
from src.utils import plot_training_curves, evaluate_and_plot_cm, save_feature_maps_and_kernels

def train_model(epochs=10, batch_size=64, lr=0.001):
    # 1. Donanım (CUDA / RTX 3060) Kontrolü
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"[DONANIM] Eğitim Aygıtı: {device.type.upper()}")
    if torch.cuda.is_available():
        print(f"[DONANIM] Ekran Kartı  : {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    # 2. Veri Yükleyicileri (DataLoaders) Hazırla
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=batch_size)
    save_sample_grid(train_loader, save_path="./assets/sample_preprocessed.png")

    # 3. Model, Kayıp Fonksiyonu (BCEWithLogitsLoss) ve Optimizasyon (Adam)
    model = BagClassifierCNN(use_regularization=True, dropout_rate=0.4).to(device)
    print(f"[MODEL] Toplam Eğitilebilir Parametre: {count_parameters(model):,}\n")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # 4. Eğitim Döngüsü
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    os.makedirs("./models", exist_ok=True)
    best_model_path = "./models/best_model.pth"

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # --- EĞİTİM (TRAIN) AŞAMASI ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)  # Boyut: (Batch, 1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100

        # --- DOĞRULAMA (VALIDATION) AŞAMASI ---
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device).unsqueeze(1)

                logits = model(images)
                loss = criterion(logits, labels)

                val_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        epoch_val_loss = val_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)

        # En iyi modeli kaydet
        saved_msg = ""
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_path)
            saved_msg = " --> [En İyi Model Kaydedildi!]"

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: %{epoch_train_acc:.2f} || "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: %{epoch_val_acc:.2f}{saved_msg}")

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"[TAMAMLANDI] Eğitim {elapsed:.1f} saniyede bitti! En İyi Val Doğruluğu: %{best_val_acc:.2f}")

    # 5. GitHub Sunumu İçin Grafikleri ve Görselleştirmeleri Üret
    plot_training_curves(history, save_path="./assets/training_curves.png")

    # En iyi ağırlıkları yükle ve Test Seti üzerinde değerlendir
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    evaluate_and_plot_cm(model, test_loader, device, save_path="./assets/confusion_matrix.png")
    save_feature_maps_and_kernels(model, test_loader, device)


if __name__ == "__main__":
    train_model(epochs=10, batch_size=64, lr=0.001)