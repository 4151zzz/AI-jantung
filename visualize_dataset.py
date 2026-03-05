"""
visualize_dataset.py
─────────────────────────────────────────────────────────────────────────────
ตรวจสอบผลรวมรูปภาพในแต่ละคลาสของ Dataset
และพล็อตกราฟแท่งเพื่อดูว่าข้อมูลสมดุลกันหรือไม่ (Class Distribution)

รัน:
    python visualize_dataset.py

ผลลัพธ์:
    - รูปภาพ dataset_distribution.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ─── Config ──────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset")
CLASSES = ["pen", "smartphone", "water_bottle", "book"]
SPLITS = ["train", "validation", "test"]

def main():
    print("=" * 60)
    print("  Dataset Visibility Check")
    print("=" * 60, "\n")

    if not os.path.exists(DATA_DIR):
        print("❌ ไม่พบโฟลเดอร์ dataset กรุณาแบ่งข้อมูลก่อนรัน")
        return

    # เก็บจำนวนข้อมูล
    counts = {split: {cls: 0 for cls in CLASSES} for split in SPLITS}

    print("📊 จำนวนรูปภาพแยกตามโฟลเดอร์:")
    for split in SPLITS:
        split_dir = os.path.join(DATA_DIR, split)
        if not os.path.exists(split_dir):
            continue
        
        print(f"\n📁 [{split.upper()}]")
        for cls in CLASSES:
            cls_dir = os.path.join(split_dir, cls)
            if os.path.exists(cls_dir):
                files = [f for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f))]
                counts[split][cls] = len(files)
                print(f"   - {cls:<15}: {len(files):>4} ภาพ")
            else:
                 print(f"   - {cls:<15}:    0 ภาพ")

    # พล็อตกราฟแท่งแบบ Stacked Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # ฐานสำหรับการวาง Stack
    bottom = np.zeros(len(CLASSES))
    colors = ['#4c72b0', '#55a868', '#c44e52'] # สีสำหรับ train, val, test

    for idx, split in enumerate(SPLITS):
        values = [counts[split][cls] for cls in CLASSES]
        p = ax.bar(CLASSES, values, 0.6, label=split.capitalize(), bottom=bottom, color=colors[idx])
        bottom += values

        # ใส่ตัวเลขบนแต่ละส่วนของ Stacked Bar (ถ้ามีรูปภาพ)
        for i, val in enumerate(values):
            if val > 0:
                 # วางตัวเลขไว้กึ่งกลางกล่อง
                 y_pos = bottom[i] - (val / 2)
                 ax.text(i, y_pos, str(val), ha='center', va='center', color='white', fontweight='bold')

    ax.set_title("Dataset Class Distribution (Balance Check)", fontsize=16, pad=15)
    ax.set_xlabel("Object Classes", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # บันทึกรูปกราฟ
    save_path = os.path.join(os.path.dirname(__file__), "dataset_distribution.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    
    print(f"\n📈 สร้างกราฟสรุปจำนวนเรียบร้อยแล้ว -> {save_path}")
    print("💡 ข้อแนะนำ: จำนวนรูปภาพของแต่ละคลาสควรมีจำนวนใกล้เคียงกัน (Balanced Dataset) เพื่อไม่ให้โมเดลเกิดอคติ")

if __name__ == "__main__":
    main()
