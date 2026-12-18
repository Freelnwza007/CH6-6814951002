import cv2
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_NAME = "hustvl/yolos-tiny"   # โมเดลตรวจจับวัตถุทั่วไป (COCO 80 คลาส มีรถ)
IMAGE_FILE = "car.jpg"             # แก้ชื่อไฟล์รูปตรงนี้
THRESHOLD = 0.7                    # ความมั่นใจขั้นต่ำ (ลองลดเป็น 0.5 ถ้ากรอบไม่ขึ้น)

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForObjectDetection.from_pretrained(MODEL_NAME)

frame = cv2.imread(IMAGE_FILE)
if frame is None:
    raise SystemExit(f"หาไฟล์ {IMAGE_FILE} ไม่เจอ: เช็กชื่อและที่อยู่ไฟล์ (ต้องอยู่โฟลเดอร์เดียวกับไฟล์นี้)")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
inputs = processor(images=rgb, return_tensors="pt")
outputs = model(**inputs)

results = processor.post_process_object_detection(
    outputs, threshold=THRESHOLD, target_sizes=[(frame.shape[0], frame.shape[1])]
)[0]

print(f"ตรวจเจอ {len(results['labels'])} วัตถุ")
for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
    box = box.int().numpy()
    text = f"{model.config.id2label[label.item()]}: {score:.2f}"
    print(text)
    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
    cv2.putText(frame, text, (box[0], box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imwrite("result_car.jpg", frame)
print("บันทึกผลที่ result_car.jpg แล้ว")

cv2.imshow("Car Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
