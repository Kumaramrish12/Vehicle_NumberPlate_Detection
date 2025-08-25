from ultralytics import YOLO
import easyocr
import cv2
import numpy as np
import time

vehicle_model = YOLO("yolov5su.pt")            
plate_model = YOLO("models/best.pt")

ocr_reader    = easyocr.Reader(['en'])         

ip_stream_url = 'http://100.109.98.10:8080/shot.jpg'

def is_inside(px1, py1, px2, py2, vx1, vy1, vx2, vy2):
    return px1 >= vx1 and py1 >= vy1 and px2 <= vx2 and py2 <= vy2

print("[INFO] Starting stream...")
while True:
    try:
        resp = cv2.VideoCapture(ip_stream_url)
        ret, frame = resp.read()
        if not ret or frame is None:
            print("[WARN] Failed to read frame")
            continue

        frame = cv2.resize(frame, (640, 360))
        out = frame.copy()

        vehicles = []
        people = []
        results = vehicle_model(frame)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = vehicle_model.names[int(box.cls[0])]

            if label in ['car', 'bus', 'truck']:
                vehicles.append((x1, y1, x2, y2))
                cv2.rectangle(out, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(out, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            elif label == 'person':
                people.append((x1, y1, x2, y2))
                cv2.rectangle(out, (x1, y1), (x2, y2), (255,0,0), 2)

        people_inside = 0
        for px1, py1, px2, py2 in people:
            for vx1, vy1, vx2, vy2 in vehicles:
                if is_inside(px1, py1, px2, py2, vx1, vy1, vx2, vy2):
                    people_inside += 1
                    break

        plate_results = plate_model(frame)[0]
        for box in plate_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(out, (x1, y1), (x2, y2), (0,0,255), 2)

            plate_crop = frame[y1:y2, x1:x2]
            if plate_crop.size > 0:
                gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                _, thresh = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                result = ocr_reader.readtext(thresh)
                if result:
                    text = result[0][1]
                    cv2.putText(out, text, (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    print(f"[FRAME] Plate: {text} | Confidence: {conf:.2f} | PeopleInside: {people_inside}")

        cv2.putText(out, f"People Inside: {people_inside}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Live Detection", out)
        key = cv2.waitKey(1)
        if key == 27:  
            break

    except Exception as e:
        print(f"[ERROR] {e}")
        time.sleep(1)

cv2.destroyAllWindows()
print("[INFO] Stream ended.")