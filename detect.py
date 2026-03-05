"""
detect.py
─────────────────────────────────────────────────────────────────────────────
Real-time Object Detection ด้วยโมเดลที่ฝึกแล้ว (object_model.pth)
ใช้ PyTorch + OpenCV
รองรับ 4 คลาส: pen, smartphone, water_bottle, book

วิธีรัน:
    python detect.py                  # ใช้กล้อง index 0
    python detect.py --camera 1       # OBS Virtual Camera
    python detect.py --threshold 0.7  # ปรับ confidence ขั้นต่ำ

ฟีเจอร์:
    ✅ แสดง class name + confidence % บน frame
    ✅ แสดง FPS มุมขวาบน
    ✅ บันทึก prediction log ลงไฟล์ CSV
    ✅ กด ESC หรือ q เพื่อออก
"""

import os
import sys
import time
import csv
import argparse
from datetime import datetime

import cv2
import numpy as np
import torch
from torchvision import transforms, models
import torch.nn as nn

# ─── Arguments ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Real-time Object Detection")
parser.add_argument("--camera", type=int, default=-1,
                    help="Camera index (-1 = scan & pick)")
parser.add_argument("--url", type=str, default="",
                    help="IP camera URL, e.g. http://192.168.1.5:8080/video")
parser.add_argument("--model", type=str,
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "object_model.pth"),
                    help="Path to trained .pth model")
parser.add_argument("--threshold", type=float, default=0.6,
                    help="Confidence threshold (0-1)")
args = parser.parse_args()

# ─── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE = 224
CLASSES  = ["pen", "smartphone", "water_bottle", "book"]
COLORS   = {
    "pen":          (0,   255, 120),
    "smartphone":   (255, 180,   0),
    "water_bottle": (0,   180, 255),
    "book":         (200,   0, 255),
}
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "prediction_log.csv")
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Image Transform (same normalization as training) ─────────────────────────
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ─── Camera Scanner ──────────────────────────────────────────────────────────
def scan_cameras(max_idx=6):
    """สแกนหากล้องที่เปิดใช้ได้"""
    found = []
    for i in range(max_idx):
        # ลองใช้ DSHOW ก่อน
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # ถ้าไม่ได้ ลองแบบ Default
            cap = cv2.VideoCapture(i)

        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
            cap.release()
    return found


def open_camera():
    """เปิดกล้อง: URL → IP camera, --camera → DSHOW, default → สแกน"""
    # ── โหมด IP Camera (มือถือผ่าน WiFi) ────────────────────────────────
    if args.url:
        print(f"\n📱  เชื่อมต่อ IP Camera: {args.url}")
        cap = cv2.VideoCapture(args.url)
        if not cap.isOpened():
            print("❌  เชื่อมต่อไม่ได้! ตรวจสอบว่า:")
            print("   1. มือถือกับ PC อยู่ WiFi เดียวกัน")
            print("   2. แอป IP Webcam กำลังทำงานอยู่")
            print("   3. URL ถูกต้อง")
            sys.exit(1)
        print("✅  เชื่อมต่อสำเร็จ!\n")
        return cap, "IP Camera"

    # ── ระบุ index ตรงๆ ───────────────────────────────────────────────────
    if args.camera >= 0:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # Fallback for OBS Virtual Camera which might not support DSHOW
            cap = cv2.VideoCapture(args.camera)
            if not cap.isOpened():
                print(f"❌  เปิดกล้อง index {args.camera} ไม่ได้")
                sys.exit(1)
        return cap, f"Camera {args.camera}"

    # ── สแกนอัตโนมัติ ─────────────────────────────────────────────────────
    print("\n🔍  กำลังสแกนกล้อง …")
    cams = scan_cameras()
    if not cams:
        print("❌  ไม่พบกล้องใดเลย!")
        print("   💡 ลองใช้กล้องมือถือ:")
        print("      python detect.py --url http://IP:8080/video")
        sys.exit(1)

    idx = cams[0]
    if len(cams) > 1:
        print(f"   พบกล้อง: {cams}")
        for c in cams:
            tag = "(อาจเป็น OBS)" if c > 0 else "(กล้องในตัว)"
            print(f"   [{c}] Camera {c}  {tag}")
        print()
        while True:
            try:
                idx = int(input("   เลือก index กล้อง: "))
                if idx in cams:
                    break
                print("   ❗ เลือกจากรายการข้างต้น")
            except ValueError:
                print("   ❗ พิมพ์ตัวเลข")
    else:
        print(f"   พบกล้อง index {idx} → ใช้อัตโนมัติ\n")

    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    return cap, f"Camera {idx}"



# ─── Load Model ──────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(args.model):
        print(f"❌  ไม่พบโมเดล: {args.model}")
        print("   กรุณา train ก่อน:  python train.py")
        sys.exit(1)

    print(f"📦  กำลังโหลดโมเดล: {args.model} …")

    # Rebuild architecture
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, len(CLASSES)),
    )

    checkpoint = torch.load(args.model, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    print(f"✅  โหลดสำเร็จ (Device: {DEVICE})")
    return model


# ─── Predict ──────────────────────────────────────────────────────────────────
def predict(model, frame):
    """รับ BGR frame → คืน (class_name, confidence)"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inp = transform(rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(inp)
        probs   = torch.softmax(outputs, dim=1)[0]
        conf, idx = torch.max(probs, 0)

    return CLASSES[idx.item()], conf.item()


# ─── CSV Logger ───────────────────────────────────────────────────────────────
class CSVLogger:
    def __init__(self, path):
        self.file   = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["timestamp", "class", "confidence"])
        print(f"📝  Log → {path}")

    def log(self, cls, conf):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.writer.writerow([ts, cls, f"{conf:.4f}"])
        self.file.flush()

    def close(self):
        self.file.close()


# ─── Draw HUD ─────────────────────────────────────────────────────────────────
def draw_hud(frame, cls_name, confidence, fps, threshold):
    h, w, _ = frame.shape
    color = COLORS.get(cls_name, (200, 200, 200))

    if confidence < threshold:
        cls_name   = "Unknown"
        confidence = 0.0
        color      = (100, 100, 100)

    # Dark overlay on top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Class name
    label = cls_name.replace("_", " ").title()
    cv2.putText(frame, label,
                (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.6,
                color, 2, cv2.LINE_AA)

    # Confidence bar
    bx, by, bw, bh = 20, 90, 300, 22
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (50, 50, 50), -1)
    filled = int(bw * confidence)
    cv2.rectangle(frame, (bx, by), (bx + filled, by + bh), color, -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (200, 200, 200), 1)
    cv2.putText(frame, f"{confidence * 100:.1f}%",
                (bx + bw + 10, by + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # FPS
    fps_text = f"FPS: {fps:.1f}"
    (fw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(frame, fps_text,
                (w - fw - 15, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 255, 180), 2)

    # Focus Area Overlay
    fh, fw = int(h * 0.6), int(w * 0.5)
    fx, fy = (w - fw) // 2, ((h - fh) // 2) + 20

    # Draw corners for the focus box
    corner_len = 30
    thick = 3
    # Top-Left
    cv2.line(frame, (fx, fy), (fx + corner_len, fy), color, thick)
    cv2.line(frame, (fx, fy), (fx, fy + corner_len), color, thick)
    # Top-Right
    cv2.line(frame, (fx + fw, fy), (fx + fw - corner_len, fy), color, thick)
    cv2.line(frame, (fx + fw, fy), (fx + fw, fy + corner_len), color, thick)
    # Bottom-Left
    cv2.line(frame, (fx, fy + fh), (fx + corner_len, fy + fh), color, thick)
    cv2.line(frame, (fx, fy + fh), (fx, fy + fh - corner_len), color, thick)
    # Bottom-Right
    cv2.line(frame, (fx + fw, fy + fh), (fx + fw - corner_len, fy + fh), color, thick)
    cv2.line(frame, (fx + fw, fy + fh), (fx + fw, fy + fh - corner_len), color, thick)

    # Subtle text hint inside frame
    cv2.putText(frame, "Scan Object Here",
                (fx + 10, fy + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    # Color border
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)

    return frame, cls_name, confidence


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    model  = load_model()
    logger = CSVLogger(LOG_PATH)

    cap, cam_label = open_camera()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    print(f"📷  {cam_label}  — กด ESC / q เพื่อออก")
    print(f"🎯  Threshold: {args.threshold * 100:.0f}%\n")

    prev_time    = time.time()
    log_cooldown = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)

        # Predict
        cls, conf = predict(model, frame)

        # FPS
        now  = time.time()
        fps  = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        # Draw
        frame, disp_cls, disp_conf = draw_hud(
            frame, cls, conf, fps, args.threshold)

        # Log (every ~1 sec)
        log_cooldown -= 1
        if disp_cls != "Unknown" and log_cooldown <= 0:
            logger.log(disp_cls, disp_conf)
            log_cooldown = 30

        cv2.imshow("Object Detection  |  ESC = Exit", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    logger.close()
    print("\n✅  ปิดโปรแกรมแล้ว")
    print(f"📄  Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
