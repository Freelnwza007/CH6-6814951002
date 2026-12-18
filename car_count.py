import cv2
from collections import Counter
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_NAME = "hustvl/yolos-tiny"
IMAGE_FILE = "car.jpg"      # แก้ชื่อไฟล์รูปตรงนี้
THRESHOLD = 0.7

# สีกรอบตามประเภทรถ (รูปแบบ BGR ของ OpenCV)
COLORS = {
    "car": (0, 255, 0),          # เขียว
    "truck": (0, 0, 255),        # แดง
    "bus": (0, 165, 255),        # ส้ม
    "motorcycle": (255, 0, 0),   # น้ำเงิน
}

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForObjectDetection.from_pretrained(MODEL_NAME)

frame = cv2.imread(IMAGE_FILE)
if frame is None:
    raise SystemExit(f"หาไฟล์ {IMAGE_FILE} ไม่เจอ: เช็กชื่อและที่อยู่ไฟล์")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
inputs = processor(images=rgb, return_tensors="pt")
outputs = model(**inputs)
results = processor.post_process_object_detection(
    outputs, threshold=THRESHOLD, target_sizes=[(frame.shape[0], frame.shape[1])]
)[0]

counter = Counter()
for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
    name = model.config.id2label[label.item()]
    if name not in COLORS:       # สนใจเฉพาะยานพาหนะ ข้ามอย่างอื่น
        continue
    counter[name] += 1
    x1, y1, x2, y2 = box.int().numpy()
    color = COLORS[name]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f"{name} {score:.2f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# เขียนสรุปลงมุมซ้ายบนของภาพ
total = sum(counter.values())
lines = [f"Total vehicles: {total}"] + [f"{k}: {v}" for k, v in counter.items()]
for i, line in enumerate(lines):
    cv2.putText(frame, line, (10, 30 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)       # ขอบดำให้อ่านง่าย
    cv2.putText(frame, line, (10, 30 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

print(dict(counter), "รวม", total)
cv2.imwrite("result_count.jpg", frame)
print("บันทึกผลที่ result_count.jpg แล้ว")
cv2.imshow("Vehicle Counter", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
