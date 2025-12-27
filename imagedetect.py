import cv2
import numpy as np

# === НАСТРОЙКИ ===
INPUT_VIDEO = 'input_video02_slow.mp4'   # Твоё видео с красным квадратом
OVERLAY_PATH = 'overlay.png'             # Полупрозрачный PNG (с альфа-каналом)
OUTPUT_VIDEO = 'output_square_overlay.mp4'

# Параметры мигания оверлея
APPEAR_DURATION = 1.0      # сколько секунд видно
DISAPPEAR_DURATION = 2.0   # сколько секунд скрыто
CYCLE = APPEAR_DURATION + DISAPPEAR_DURATION

OVERALL_ALPHA = 0.7        # общая прозрачность оверлея (0.0 — полностью прозрачно, 1.0 — нет)

# === ЗАГРУЗКА ОВЕРЛЕЯ ===
overlay_original = cv2.imread(OVERLAY_PATH, cv2.IMREAD_UNCHANGED)
if overlay_original is None:
    raise FileNotFoundError(f"Не найден файл: {OVERLAY_PATH}. Положи overlay.png в ту же папку!")

# === ВИДЕО ===
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise ValueError("Не удалось открыть видео. Проверь путь к файлу.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

print("Обработка видео началась...")
print(f"Оверлей будет мигать: видно {APPEAR_DURATION} сек, скрыто {DISAPPEAR_DURATION} сек")

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Определяем, должен ли оверлей быть видимым в этом кадре
    elapsed_time = frame_count / fps
    cycle_time = elapsed_time % CYCLE
    should_show = cycle_time < APPEAR_DURATION

    # Конвертируем в HSV для трекинга красного цвета
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Диапазоны для красного цвета (два диапазона, потому что красный "переходит" через 0-180)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv_frame, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv_frame, lower_red2, upper_red2)
    mask = mask1 + mask2

    # Убираем шум
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=4)

    # Находим контуры
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours and should_show:
        # Берём самый большой контур — это наш красный квадрат
        largest = max(contours, key=cv2.contourArea)
        
        # Минимальный размер, чтобы не реагировать на мелкий шум
        if cv2.contourArea(largest) > 5000:  
            x, y, w, h = cv2.boundingRect(largest)

            # Масштабируем оверлей под размер квадрата
            overlay_resized = cv2.resize(overlay_original, (w, h))

            # Область на кадре
            roi = frame[y:y+h, x:x+w].copy()

            # Блендинг с альфа-каналом
            overlay_bgr = overlay_resized[:, :, :3]
            alpha_mask = overlay_resized[:, :, 3] / 255.0 * OVERALL_ALPHA

            for c in range(3):
                roi[:, :, c] = (alpha_mask * overlay_bgr[:, :, c] +
                                (1 - alpha_mask) * roi[:, :, c])

            # Вставляем обратно
            frame[y:y+h, x:x+w] = roi

            # Отладка: зелёная рамка вокруг квадрата
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

    # Записываем кадр
    out.write(frame)

    # Показываем в окне
    cv2.imshow('Результат: оверлей мигает на квадрате (Q — выйти)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождаем всё
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Готово! Видео сохранено как: {OUTPUT_VIDEO}")