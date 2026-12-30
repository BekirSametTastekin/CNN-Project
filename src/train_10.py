import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.model import BagClassifierCNN

MODEL_YOLU = "./models/model_10.pth"


def dogruluk(model, loader, device):
    model.eval()
    dogru, toplam = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            dogru += (model(x).argmax(1) == y).sum().item()
            toplam += y.size(0)
    return 100 * dogru / toplam


def main(epochs=10):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Eğitim aygıtı:", device)

    # app.py ile aynı boyut ve normalizasyon
    donusum = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    tum = datasets.FashionMNIST("./data", train=True, download=True, transform=donusum)
    test = datasets.FashionMNIST("./data", train=False, download=True, transform=donusum)
    egitim, dogrulama = random_split(tum, [54000, 6000])

    egitim_dl = DataLoader(egitim, batch_size=64, shuffle=True)
    dogrulama_dl = DataLoader(dogrulama, batch_size=256)
    test_dl = DataLoader(test, batch_size=256)

    model = BagClassifierCNN(num_classes=10).to(device)
    kayip_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    os.makedirs("./models", exist_ok=True)
    en_iyi = 0.0
    for epoch in range(1, epochs + 1):
        basla = time.time()
        model.train()
        for x, y in egitim_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            kayip_fn(model(x), y).backward()
            opt.step()

        acc = dogruluk(model, dogrulama_dl, device)
        if acc > en_iyi:
            en_iyi = acc
            torch.save(model.state_dict(), MODEL_YOLU)
        print(f"Epoch {epoch}/{epochs} | doğrulama: %{acc:.2f} | {time.time() - basla:.0f} sn")

    model.load_state_dict(torch.load(MODEL_YOLU, map_location=device, weights_only=True))
    print(f"Test doğruluğu: %{dogruluk(model, test_dl, device):.2f}")
    print("Model kaydedildi:", MODEL_YOLU)


if __name__ == "__main__":
    main()
