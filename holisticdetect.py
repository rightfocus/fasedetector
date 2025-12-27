import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import filedialog
import multiprocessing


from ultralytics import YOLO
from ultralytics import settings  # ← новая строка

import pygame
pygame.init()
screen = pygame.display.set_mode((600, 600))  # размер окна
pygame.display.set_caption('Multi-Person Detection')

def yolo_init():
    results_yolo = yolo_model(frame, classes=[0], conf=0.5, verbose=False, show=False, visualize=False, save=False)
    for r in results_yolo:
        boxes = r.boxes
        if boxes is not None:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0]

                if conf > 0.5:  # уверенность
                    # Кроп человека с отступом
                    margin = 50
                    crop_x1 = max(0, x1 - margin)
                    crop_y1 = max(0, y1 - margin)
                    crop_x2 = min(width, x2 + margin)
                    crop_y2 = min(height, y2 + margin)

                    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

                    if crop.size == 0:
                        continue

                    # === 2. MediaPipe на кропе ===
                    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    results = holistic.process(rgb_crop)

                    offset_x = crop_x1
                    offset_y = crop_y1

                    # Рисуем рамку YOLO вокруг человека
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)
                    cv2.putText(frame, f'Person {i+1}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
  

# === YOLO для детекции людей ===
yolo_model = YOLO('yolov8n.pt')  # nano — быстро, скачается автоматически при первом запуске

# === MediaPipe Holistic ===
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.2,
    min_tracking_confidence=0.2
)

# === Выбор файла ===
root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Выберите видео",
    filetypes=(("MP4 files", "*.mp4"), ("All files", "*.*"))
)

if not file_path:
    print("Файл не выбран. Выход.")
    exit()

print(f"Выбран: {file_path}")

INPUT_VIDEO = file_path.replace('\\', '/')
OVERLAY_PATH = 'overlay.png'
OUTPUT_VIDEO = 'output_multi_person.mp4'

# Загрузка оверлея (если нужно потом)
overlay_original = cv2.imread(OVERLAY_PATH, cv2.IMREAD_UNCHANGED)

# === Видео ===
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise ValueError("Не удалось открыть видео")


fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

cv2.namedWindow('Multi-Person Detection', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Multi-Person Detection', 600, 600)

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    
    # === 1. YOLO детектит людей ===
    results_yolo = yolo_model(frame, classes=[0], conf=0.5, verbose=False, show=False, visualize=False, save=False)

    for r in results_yolo:
        boxes = r.boxes
        if boxes is not None:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0]

                if conf > 0.5:  # уверенность
                    # Кроп человека с отступом
                    margin = 50
                    crop_x1 = max(0, x1 - margin)
                    crop_y1 = max(0, y1 - margin)
                    crop_x2 = min(width, x2 + margin)
                    crop_y2 = min(height, y2 + margin)

                    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

                    if crop.size == 0:
                        continue

                    # === 2. MediaPipe на кропе ===
                    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    results = holistic.process(rgb_crop)

                    offset_x = crop_x1
                    offset_y = crop_y1

                    # Рисуем рамку YOLO вокруг человека
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)
                    cv2.putText(frame, f'Person {i+1}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

                    # === Глаза ===
                    # if results.face_landmarks:
                    #     lm_face = results.face_landmarks.landmark
                    #     h_crop, w_crop, _ = crop.shape

                    #     key_indices = [1, 468, 473, 13, 14]  # нос, глаза, губы
                    #     for idx in key_indices:
                    #         if idx < len(lm_face):
                    #             lm = lm_face[idx]
                    #             x = int(lm.x * w_crop) + offset_x
                    #             y = int(lm.y * h_crop) + offset_y
                    #             cv2.circle(frame, (x, y), 8, (255, 255, 0), -1)  # голубые точки

                    # === Плечи + шея ===
                    # if results.pose_landmarks:
                    #     lm_pose = results.pose_landmarks.landmark
                    #     h_crop, w_crop, _ = crop.shape

                    #     left_shoulder = lm_pose[mp_holistic.PoseLandmark.LEFT_SHOULDER]
                    #     right_shoulder = lm_pose[mp_holistic.PoseLandmark.RIGHT_SHOULDER]

                    #     lx = int(left_shoulder.x * w_crop) + offset_x
                    #     ly = int(left_shoulder.y * h_crop) + offset_y
                    #     rx = int(right_shoulder.x * w_crop) + offset_x
                    #     ry = int(right_shoulder.y * h_crop) + offset_y

                    #     neck_x = (lx + rx) // 2
                    #     neck_y = (ly + ry) // 2

                    #     cv2.circle(frame, (lx, ly), 15, (0, 255, 255), -1)
                    #     cv2.circle(frame, (rx, ry), 15, (0, 255, 255), -1)
                    #     cv2.circle(frame, (neck_x, neck_y), 20, (255, 0, 255), -1)


    # Запись и показ
    out.write(frame)
    
    cv2.imshow('Multi-Person Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


    

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Готово! Видео сохранено: {OUTPUT_VIDEO}")
