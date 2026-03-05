"""
split_dataset.py
─────────────────────────────────────────────────────────────────────────────
สคริปต์ช่วยสับไพ่และแบ่งรูปภาพอัตโนมัติ (Train, Validation, Test)

วิธีใช้:
1. สร้างโฟลเดอร์ชื่อ raw_images ไว้ในโปรเจกต์
2. เอาโฟลเดอร์ย่อยคลาส (pen, smartphone, water_bottle, book) ไปวางข้างในที่มีรูปเต็มๆ
3. รันสคริปต์: python split_dataset.py
ระบบจะแบ่งรูปไปยัง dataset/train, dataset/validation, dataset/test ให้อัตโนมัติตามสัดส่วน
"""

import os
import shutil
import random

# ─── Config ──────────────────────────────────────────────────────────────────
SOURCE_DIR = "raw_images" 
DATASET_DIR = "dataset"
CLASSES = ["pen", "smartphone", "water_bottle", "book"]
SPLIT_RATIO = {"train": 0.70, "validation": 0.15, "test": 0.15}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(base_dir, SOURCE_DIR)
    dest_dir = os.path.join(base_dir, DATASET_DIR)

    if not os.path.exists(src_dir):
        print(f"❌ ไม่พบโฟลเดอร์ต้นทาง: {src_dir}")
        print("💡 โปรดสร้างโฟลเดอร์ 'raw_images' และนำรูปไปใส่แยกคลาสไว้ในนั้นก่อนครับ")
        os.makedirs(src_dir, exist_ok=True)
        for cls in CLASSES:
            os.makedirs(os.path.join(src_dir, cls), exist_ok=True)
        return

    print(f"🔀 กำลังแบ่งรูปภาพจาก {SOURCE_DIR}/ ไปที่ {DATASET_DIR}/ ...\n")

    for cls in CLASSES:
        cls_src = os.path.join(src_dir, cls)
        if not os.path.isdir(cls_src):
            print(f"   ⚠️ ไม่พบโฟลเดอร์ต้นทางของของ: {cls_src}")
            continue

        files = [f for f in os.listdir(cls_src) if os.path.splitext(f)[1].lower() in VALID_EXTS]
        if not files:
             print(f"   ⚠️ ไม่มีรูปภาพใน: {cls_src}")
             continue

        random.seed(42) # ล็อก Seed ให้สุ่มได้เหมือนเดิมทุกครั้ง
        random.shuffle(files)

        total = len(files)
        n_train = int(total * SPLIT_RATIO["train"])
        n_val   = int(total * SPLIT_RATIO["validation"])
        n_test  = total - n_train - n_val

        splits = {
            "train": files[:n_train],
            "validation": files[n_train:n_train+n_val],
            "test": files[n_train+n_val:]
        }

        # ลบข้อมูลเก่าใน dataset ก่อน (ถ้าต้องการ) 
        # เพื่อป้องการ copy ซ้ำไปซ้ำมา
        for split_name in splits.keys():
            old_dir = os.path.join(dest_dir, split_name, cls)
            if os.path.exists(old_dir):
                shutil.rmtree(old_dir)

        for split_name, split_files in splits.items():
            cls_dest = os.path.join(dest_dir, split_name, cls)
            os.makedirs(cls_dest, exist_ok=True)
            for f in split_files:
                shutil.copy2(os.path.join(cls_src, f), os.path.join(cls_dest, f))

        print(f"✅ {cls:<15} : รวม {total:>3} ภาพ -> Train: {n_train}, Val: {n_val}, Test: {n_test}")

    print("\n🎉 แบ่งข้อมูลเสร็จเรียบร้อย! พร้อมนำไปใช้งาน")

if __name__ == "__main__":
    main()
