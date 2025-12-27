import cv2
import mediapipe as mp
import numpy as np

import tkinter as tk
from tkinter import filedialog

#Выбор файла видео
root = tk.Tk()
root.withdraw() # Скрываем основное окно Tkinter

# 2. Открытие диалога выбора файла
file_path = filedialog.askopenfilename(
    title="Выберите файл",
    initialdir="/", # Начальная папка
    filetypes=(("mp4", "*.mp4"), ("Все файлы", "*.*"))
)

# 3. Проверка, был ли файл выбран
if file_path:
    print(f"Выбранный файл: {file_path}")
    # Здесь можно открыть и обработать файл
else:
    print("Файл не был выбран.")



# MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# === НАСТРОЙКИ ===
INPUT_VIDEO = file_path.replace('\\','/')
OVERLAY_PATH = 'overlay.png'
OUTPUT_VIDEO = 'output_'+file_path+'.mp4'

APPEAR_DURATION = 1.0
DISAPPEAR_DURATION = 2.0
CYCLE = APPEAR_DURATION + DISAPPEAR_DURATION
OVERALL_ALPHA = 0.7

# Загрузка оверлея
overlay_original = cv2.imread(OVERLAY_PATH, cv2.IMREAD_UNCHANGED)
if overlay_original is None:
    raise FileNotFoundError(f"Не найден {OVERLAY_PATH}")

# === КЛЮЧЕВОЕ: СНИЖАЕМ ПОРОГИ ДО МАКСИМУМА ЧУВСТВИТЕЛЬНОСТИ ===
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=2,                     # на всякий случай
    refine_landmarks=True,
    min_detection_confidence=0.5,        # было 0.5 → теперь ловит даже слабые лица
    min_tracking_confidence=0.5          # было 0.5 → лучше держит трекинг
)

# Видео

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise ValueError("Видео не открылось")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))-300

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))
# Окно с нормальным размером
cv2.namedWindow('Face Mesh + Мигание оверлея (Q — выйти)', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Face Mesh + Мигание оверлея (Q — выйти)', 600, 600)  # подбери под свой экран, например 1000x600


out.set(cv2.CAP_PROP_FRAME_HEIGHT, height)


frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Мигание оверлея
    elapsed_time = frame_count / fps
    cycle_time = elapsed_time % CYCLE
    should_show = cycle_time < APPEAR_DURATION

    # Обработка MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    # === ОТЛАДКА: всегда показываем, детектится ли лицо ===
    if results.multi_face_landmarks:
        #print(f"Кадр {frame_count}: ЛИЦО НАЙДЕНО! 🎉")


        for face_landmarks in results.multi_face_landmarks:
            # Рисуем сетку — теперь должна появиться!
            
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
            
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())

    # Наложение оверлея только когда лицо найдено и по расписанию
    # if results.multi_face_landmarks and should_show:
    #     for face_landmarks in results.multi_face_landmarks:
    #         h, w, _ = frame.shape
    #         x_coords = [lm.x * w for lm in face_landmarks.landmark]
    #         y_coords = [lm.y * h for lm in face_landmarks.landmark]
    #         x_min, x_max = int(min(x_coords)), int(max(x_coords))
    #         y_min, y_max = int(min(y_coords)), int(max(y_coords))

    #         padding = 0.3  # чуть больше отступа
    #         x_min = max(0, int(x_min - (x_max - x_min) * padding))
    #         y_min = max(0, int(y_min - (y_max - y_min) * padding))
    #         x_max = min(w, int(x_max + (x_max - x_min) * padding))
    #         y_max = min(h, int(y_max + (y_max - y_min) * padding))

    #         face_w = x_max - x_min
    #         face_h = y_max - y_min
    #         if face_w <= 0 or face_h <= 0:
    #             continue

    #         overlay_resized = cv2.resize(overlay_original, (face_w, face_h))
    #         roi = frame[y_min:y_max, x_min:x_max].copy()

    #         overlay_bgr = overlay_resized[:, :, :3]
    #         alpha_mask = overlay_resized[:, :, 3] / 255.0 * OVERALL_ALPHA

    #         for c in range(3):
    #             roi[:, :, c] = (alpha_mask * overlay_bgr[:, :, c] + (1 - alpha_mask) * roi[:, :, c])

    #         frame[y_min:y_max, x_min:x_max] = roi

    #         # Зелёная рамка для отладки
    #         cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)

    out.write(frame)
    cv2.imshow('Face Mesh + Мигание оверлея (Q — выйти)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Готово!")