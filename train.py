"""
train.py
─────────────────────────────────────────────────────────────────────────────
ฝึกโมเดล Object Recognition ด้วย MobileNetV2 (Transfer Learning)
ใช้ PyTorch + torchvision
รองรับ 4 คลาส: pen, smartphone, water_bottle, book

วิธีรัน:
    python train.py

ผลลัพธ์:
    - object_model.pth    (โมเดลที่ฝึกแล้ว)
    - training_plot.png   (กราฟ accuracy & loss)
"""

import os
import copy
import shutil
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, transforms, models

# ─── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE    = 224
BATCH_SIZE  = 16          # เล็กลงเพราะ dataset น้อย
EPOCHS      = 30
NUM_CLASSES = 4
CLASSES     = ["pen", "smartphone", "water_bottle", "book"]
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "dataset")
MODEL_OUT   = os.path.join(BASE_DIR, "object_model.pth")
PLOT_OUT    = os.path.join(BASE_DIR, "training_plot.png")
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VALID_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


# ─── Auto-split: ย้าย 20% จาก train → validation ถ้า val ว่าง ──────────────
def auto_split_dataset(split_ratio=0.2):
    """ถ้า validation ว่าง จะ copy ภาพ 20% จาก train มาใส่ validation อัตโนมัติ"""
    val_dir   = os.path.join(DATA_DIR, "validation")
    train_dir = os.path.join(DATA_DIR, "train")

    # เช็คว่า validation มีภาพอยู่แล้วหรือไม่
    val_has_images = False
    for cls in CLASSES:
        cls_val = os.path.join(val_dir, cls)
        if os.path.isdir(cls_val):
            files = [f for f in os.listdir(cls_val)
                     if os.path.splitext(f)[1].lower() in VALID_EXTS]
            if files:
                val_has_images = True
                break

    if val_has_images:
        return  # validation มีภาพแล้ว ไม่ต้องทำอะไร

    print("📂  Validation ว่าง → แบ่งภาพจาก train อัตโนมัติ (20%) …")
    for cls in CLASSES:
        cls_train = os.path.join(train_dir, cls)
        cls_val   = os.path.join(val_dir, cls)
        os.makedirs(cls_val, exist_ok=True)

        if not os.path.isdir(cls_train):
            continue

        files = [f for f in os.listdir(cls_train)
                 if os.path.splitext(f)[1].lower() in VALID_EXTS]
        random.shuffle(files)
        n_val = max(1, int(len(files) * split_ratio))
        val_files = files[:n_val]

        for f in val_files:
            src = os.path.join(cls_train, f)
            dst = os.path.join(cls_val, f)
            shutil.copy2(src, dst)

        print(f"   {cls}: {len(files)} train → {n_val} copied to validation")
    print()


# ─── 1. Data Transforms & Loading ────────────────────────────────────────────
def build_dataloaders():
    auto_split_dataset()   # แบ่ง validation อัตโนมัติถ้าจำเป็น

    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
        "validation": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
        for x in ["train", "validation"]
    }
    dataloaders = {
        x: torch.utils.data.DataLoader(
            image_datasets[x], batch_size=BATCH_SIZE,
            shuffle=(x == "train"), num_workers=0
        )
        for x in ["train", "validation"]
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ["train", "validation"]}

    print(f"📂  Classes : {image_datasets['train'].classes}")
    print(f"📊  Train   : {dataset_sizes['train']} images")
    print(f"📊  Val     : {dataset_sizes['validation']} images")
    print(f"🖥️   Device  : {DEVICE}\n")

    return dataloaders, dataset_sizes


# ─── 2. Build MobileNetV2 Model ──────────────────────────────────────────────
def build_model():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze all base layers
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
    )

    model = model.to(DEVICE)
    return model


# ─── 3. Training Function ────────────────────────────────────────────────────
def train_model(model, dataloaders, dataset_sizes, num_epochs, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                factor=0.5, patience=3)

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    history = {"train_loss": [], "val_loss": [],
               "train_acc": [], "val_acc": []}

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 40)

        for phase in ["train", "validation"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc  = running_corrects.double() / dataset_sizes[phase]

            tag = "Train" if phase == "train" else "Val  "
            print(f"  {tag} Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.4f}")

            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc.item())
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc.item())
                scheduler.step(epoch_loss)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
        print()

    print(f"✅  Best Val Accuracy: {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model, history


# ─── 4. Fine-tuning ──────────────────────────────────────────────────────────
def fine_tune(model, dataloaders, dataset_sizes, num_epochs=10):
    print("\n🔓  Fine-tuning: unfreezing last 5 feature blocks …")
    # Unfreeze last 5 blocks of features
    for param in model.features[-5:].parameters():
        param.requires_grad = True

    model, history = train_model(model, dataloaders, dataset_sizes,
                                  num_epochs, lr=1e-5)
    return model, history


# ─── 5. Plot ──────────────────────────────────────────────────────────────────
def save_plot(h1, h2=None):
    acc   = h1["train_acc"]  + (h2["train_acc"]  if h2 else [])
    vacc  = h1["val_acc"]    + (h2["val_acc"]    if h2 else [])
    loss  = h1["train_loss"] + (h2["train_loss"] if h2 else [])
    vloss = h1["val_loss"]   + (h2["val_loss"]   if h2 else [])

    epochs = range(1, len(acc) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("MobileNetV2 Training – Object Recognition", fontsize=14)

    ax1.plot(epochs, acc,  "b-o", markersize=4, label="Train Acc")
    ax1.plot(epochs, vacc, "r-o", markersize=4, label="Val Acc")
    ax1.set_title("Accuracy"); ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy"); ax1.legend(); ax1.grid(True)

    ax2.plot(epochs, loss,  "b-o", markersize=4, label="Train Loss")
    ax2.plot(epochs, vloss, "r-o", markersize=4, label="Val Loss")
    ax2.set_title("Loss"); ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss"); ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=150)
    print(f"📊  บันทึกกราฟแล้ว → {PLOT_OUT}")


# ─── 6. Main ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Custom Object Recognition — Training (PyTorch)")
    print(f"  Classes : {CLASSES}")
    print(f"  Epochs  : {EPOCHS} + 10 (fine-tune)")
    print("=" * 60, "\n")

    dataloaders, dataset_sizes = build_dataloaders()
    model = build_model()

    # Phase 1: Train head only
    print("🚀  Phase 1: Training classifier head …\n")
    model, history1 = train_model(model, dataloaders, dataset_sizes, EPOCHS)

    # Phase 2: Fine-tune
    model, history2 = fine_tune(model, dataloaders, dataset_sizes, 10)

    # Save model
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": CLASSES,
    }, MODEL_OUT)
    print(f"\n💾  บันทึกโมเดลแล้ว → {MODEL_OUT}")

    # Plot
    save_plot(history1, history2)
    print("\n✅  เสร็จสิ้น!")


if __name__ == "__main__":
    main()
