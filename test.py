"""
test.py
─────────────────────────────────────────────────────────────────────────────
ทดสอบความแม่นยำของโมเดล (Model Evaluation) บนชุดข้อมูล Test
รัน:
    python test.py

ผลลัพธ์:
    - แสดงค่า Accuracy แบบรวม และแบบแยกแต่ละคลาส (Classification Report)
    - สร้างรูปภาพ confusion_matrix.png
"""

import os
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# ─── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE = 224
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, "dataset", "test")
MODEL_PATH = os.path.join(BASE_DIR, "object_model.pth")
PLOT_OUT = os.path.join(BASE_DIR, "confusion_matrix.png")

def main():
    print("=" * 60)
    print("  Custom Object Recognition — Model Evaluation (Test)")
    print("=" * 60, "\n")

    if not os.path.exists(TEST_DIR):
        print(f"❌ ไม่พบโฟลเดอร์ {TEST_DIR}")
        print("   กรุณาเพิ่มรูปภาพสำหรับทดสอบลงในโฟลเดอร์ dataset/test/ ตามด้วยโฟลเดอร์ของแต่ละคลาส")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"❌ ไม่พบไฟล์โมเดล {MODEL_PATH}")
        print("   กรุณาเทรนโมเดลก่อน (python train.py)")
        return

    # 1. Transform same as validation
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    test_dataset = datasets.ImageFolder(TEST_DIR, test_transform)
    if len(test_dataset) == 0:
        print("❌ ไม่พบรูปภาพในโฟลเดอร์ test กรุณาใส่รูปภาพก่อนรัน")
        return

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    classes = test_dataset.classes
    print(f"📂 พบข้อมูล Test: {len(test_dataset)} ภาพ")
    print(f"🏷️ คลาสทั้งหมด: {classes}\n")

    # 2. Build Model & Load Weights
    print(f"📦 กำลังโหลดโมเดล...")
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, len(classes)),
    )
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    # 3. Predict on Test Set
    all_preds = []
    all_labels = []

    print("🚀 เริ่มทำการทดสอบโมเดล...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 4. Evaluation Report
    print("\n📊 สรุปผลการทดสอบ (Classification Report):")
    # Add zero_division parameter to prevent warning if a class is not predicted
    report = classification_report(all_labels, all_preds, target_names=classes, digits=4, zero_division=0)
    print(report)

    # 5. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix (Test Set)")
    plt.ylabel('Actual Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=150)
    print(f"📉 บันทึกกราฟ Confusion Matrix แล้ว → {PLOT_OUT}")
    print("\n✅ เสร็จสิ้น!")

if __name__ == "__main__":
    main()
