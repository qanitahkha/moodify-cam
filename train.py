"""Pelatihan v2 ResEmoteNet pada FER2013 (disarankan di Colab GPU).

Struktur data: data/train/<kelas>/*.jpg dan data/test/<kelas>/*.jpg
Perbaikan dari versi UAS:
- validation set dipisah dari data latih; data uji hanya dipakai sekali di akhir
- augmentasi lebih kuat, class weight, label smoothing (mengurangi overfitting)
- OneCycleLR, early stopping, resume jika Colab terputus
"""
import argparse
import os
import random

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from approach.ResEmoteNet import ResEmoteNet
from core import EVAL_TF, MEAN, STD

TRAIN_TF = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.4, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
])


def evaluate(model, loader, device, tta=False):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x).softmax(1)
            if tta:
                out = (out + model(torch.flip(x, dims=[3])).softmax(1)) / 2
            y_pred += out.argmax(1).cpu().tolist()
            y_true += y.tolist()
    return np.mean(np.array(y_true) == np.array(y_pred)), y_true, y_pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--out", default=".", help="folder hasil (bisa folder Google Drive)")
    a = p.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    aug = datasets.ImageFolder(f"{a.data}/train", TRAIN_TF)
    plain = datasets.ImageFolder(f"{a.data}/train", EVAL_TF)
    test = datasets.ImageFolder(f"{a.data}/test", EVAL_TF)
    classes = [c.capitalize() for c in aug.classes]
    tr_idx, va_idx = train_test_split(np.arange(len(aug)), test_size=0.1,
                                      stratify=aug.targets, random_state=42)
    kw = dict(batch_size=a.batch, num_workers=2, pin_memory=amp)
    train_dl = DataLoader(Subset(aug, tr_idx), shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(Subset(plain, va_idx), **kw)
    test_dl = DataLoader(test, **kw)

    # akar dari inverse frequency: membantu kelas kecil tanpa terlalu ekstrem
    counts = np.bincount(np.array(aug.targets)[tr_idx])
    w = torch.tensor(np.sqrt(counts.mean() / counts), dtype=torch.float32, device=device)

    model = ResEmoteNet().to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                                                steps_per_epoch=len(train_dl))
    scaler = torch.amp.GradScaler(enabled=amp)

    best, wait, start = 0.0, 0, 0
    last, best_path = f"{a.out}/last.pth", f"{a.out}/best_model.pth"
    if os.path.exists(last):
        s = torch.load(last, map_location=device)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        best, wait, start = s["best"], s["wait"], s["epoch"] + 1
        print(f"Lanjut dari epoch {start + 1}")

    for epoch in range(start, a.epochs):
        if wait >= a.patience:
            break
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        val_acc = evaluate(model, val_dl, device)[0]
        print(f"epoch {epoch + 1}: loss {total / len(train_dl):.4f} | val acc {val_acc:.4f}")
        if val_acc > best:
            best, wait = val_acc, 0
            torch.save({"model_state_dict": model.state_dict(), "classes": classes}, best_path)
        else:
            wait += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best": best, "wait": wait, "epoch": epoch}, last)

    model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])
    acc, y_true, y_pred = evaluate(model, test_dl, device, tta=True)
    report = (f"Best val acc: {best:.4f}\nTest acc (TTA): {acc:.4f}\n\n"
              + classification_report(y_true, y_pred, target_names=classes, digits=4))
    print(report)
    with open(f"{a.out}/evaluation_report_v2.txt", "w") as f:
        f.write(report)


if __name__ == "__main__":
    main()
