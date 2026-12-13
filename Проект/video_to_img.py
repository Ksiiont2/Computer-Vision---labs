import cv2
import os

file_path = input("Введите путь к файлу (например: pict/e5/vvideo.mp4): ")
file_save = input("Введитн петь к месту сохранения(например: pict/e5): ")

def extract_frames(video_path, output_dir, frame_step=10, blur_threshold=100.0):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Берем каждый frame_step-й кадр
        if frame_count % frame_step == 0:
            # Проверка на размытие (дисперсия лапласиана)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

            # Если кадр четкий (не смазан), сохраняем
            if blur_score > blur_threshold:
                filename = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
                cv2.imwrite(filename, frame)
                saved_count += 1
                print(f"Сохранен {filename} (Blur score: {blur_score:.1f})")
            else:
                print(f"Пропущен кадр {frame_count} (Слишком размыт: {blur_score:.1f})")

        frame_count += 1

    cap.release()
    print(f"\nГотово! Сохранено {saved_count} кадров в '{output_dir}'.")


extract_frames(file_path, file_save, frame_step=10)
