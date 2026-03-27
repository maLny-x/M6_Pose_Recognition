import cv2
import mediapipe as mp
import numpy as np
import json
import time
from datetime import datetime
from ultralytics import YOLO

# --- ПРАВИЛЬНА ІНІЦІАЛІЗАЦІЯ MEDIAPIPE ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose_tracker = mp_pose.Pose(
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

# --- НАЛАШТУВАННЯ ---
LOG_FILE = "heimdall_events.json"
ANOMALY_LYING_TIME = 30  # секунд
ANOMALY_BENT_TIME = 15   # секунд

# Ініціалізація YOLO для детекції телефону
print("[INFO] Завантаження YOLOv8 для твоєї RTX 4060...")
yolo_model = YOLO("yolov8n.pt") 

# Словник для аналітики
person_data = {
    "start_time": time.time(),
    "last_pose": "Unknown",
    "pose_start_time": time.time(),
}

def log_event(event_type, details):
    entry = {
        "timestamp": datetime.now().isoformat(),
        "event": event_type,
        "details": details
    }
    with open(LOG_FILE, "a", encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def determine_pose(landmarks):
    # Отримуємо Y-координати ключових точок
    # 0 - вгорі екрану, 1 - внизу
    nose_y = landmarks[mp_pose.PoseLandmark.NOSE].y
    shld_y = (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y + landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y) / 2
    hip_y = (landmarks[mp_pose.PoseLandmark.LEFT_HIP].y + landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y) / 2
    ankle_y = (landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y + landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].y) / 2
    
    height = abs(ankle_y - shld_y)
    
    # 1. Лежить (Мала вертикальна відстань між плечима та гомілками)
    if height < 0.25: 
        return "Lying", (0, 0, 255) # Червоний
    
    # 2. Нахилена (Плечі опустилися майже до рівня стегон)
    if shld_y > hip_y - 0.1: 
        return "Bent", (0, 255, 255) # Жовтий
    
    # 3. Сидить (Відстань середня, голова відносно низько)
    if height < 0.55: 
        return "Sitting", (0, 255, 0) # Зелений
    
    # 4. Стоїть
    return "Standing", (0, 255, 0) # Зелений

# Запуск камери
cap = cv2.VideoCapture(0)
print("[INFO] Heimdall активовано. Моніторинг розпочато...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. Детекція телефону через YOLO
    yolo_results = yolo_model(frame, verbose=False)
    phone_detected = False
    for r in yolo_results:
        for box in r.boxes:
            if yolo_model.names[int(box.cls[0])] == 'cell phone':
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

    # 2. Детекція пози через MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_tracker.process(rgb_frame)
    
    current_pose = "Unknown"
    color = (255, 0, 0) # Синій для невідомого

    if results.pose_landmarks:
        current_pose, color = determine_pose(results.pose_landmarks.landmark)
        
        # Малюємо скелет
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
        )

        # Аналітика зміни пози
        if current_pose != person_data["last_pose"]:
            log_event("pose_change", {"from": person_data["last_pose"], "to": current_pose})
            person_data["last_pose"] = current_pose
            person_data["pose_start_time"] = time.time()
        
        pose_duration = int(time.time() - person_data["pose_start_time"])
        
        # Перевірка аномалій
        if current_pose == "Lying" and pose_duration > ANOMALY_LYING_TIME:
            cv2.putText(frame, "!!! EMERGENCY: FALL !!!", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 4)
        
        if phone_detected:
            color = (0, 0, 255) # Змінюємо колір на червоний
            cv2.putText(frame, "WARNING: PHONE", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # 3. ІНТЕРФЕЙС
    cv2.rectangle(frame, (0, 0), (350, 130), (0,0,0), -1) # Чорна панель
    total_time = int(time.time() - person_data["start_time"])
    
    cv2.putText(frame, f"STATUS: {current_pose}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"IN FRAME: {total_time}s", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    cv2.putText(frame, f"POSE TIME: {int(time.time() - person_data.get('pose_start_time', time.time()))}s", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.imshow("Heimdall System - M6 Project", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()