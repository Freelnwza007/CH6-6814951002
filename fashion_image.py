import cv2
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# โหลดโมเดล
processor = AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
model = AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")

# อ่านรูปจากไฟล์ (แก้ชื่อไฟล์ตรงนี้ถ้าใช้ชื่ออื่น)
frame = cv2.imread("test.jpg")
if frame is None:
    raise SystemExit("หาไฟล์ test.jpg ไม่เจอ: เช็กชื่อและที่อยู่ไฟล์ (ต้องอยู่โฟลเดอร์เดียวกับไฟล์นี้)")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
inputs = processor(images=rgb, return_tensors="pt")
outputs = model(**inputs)

# threshold = ความมั่นใจขั้นต่ำ (ลองลดเป็น 0.5 ถ้าไม่มีกรอบขึ้น)
results = processor.post_process_object_detection(
    outputs, threshold=0.7, target_sizes=[(frame.shape[0], frame.shape[1])]
)[0]

for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
    box = box.int().numpy()
    text = f"{model.config.id2label[label.item()]}: {score:.2f}"
    print(text)
    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
    cv2.putText(frame, text, (box[0], box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

cv2.imwrite("result.jpg", frame)   # เซฟรูปผลลัพธ์ไว้แนบ README
print("บันทึกผลที่ result.jpg แล้ว")

cv2.imshow("YOLOS Object Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
