"""
setup_dirs.py
─────────────
สร้างโครงสร้างโฟลเดอร์ dataset ให้อัตโนมัติ

รัน:  python setup_dirs.py
"""

import os

CLASSES  = ["pen", "smartphone", "water_bottle", "book"]
SPLITS   = ["train", "validation", "test"]
BASE_DIR = os.path.join(os.path.dirname(__file__), "dataset")

for split in SPLITS:
    for cls in CLASSES:
        path = os.path.join(BASE_DIR, split, cls)
        os.makedirs(path, exist_ok=True)
        print(f"  ✅  {path}")

print("\n📁  สร้างโฟลเดอร์ทั้งหมดเรียบร้อย!")
print("📌  กรุณาใส่รูปภาพลงในแต่ละโฟลเดอร์ก่อน train")
print("    แนะนำ: ≥ 50-100 ภาพ / class / split")
