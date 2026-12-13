import os
import cv2
import numpy as np
from rembg import remove, new_session
from pathlib import Path


def process_folder(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Загружаем сессию (модель)
    print("Загрузка модели U^2-Net...")
    session = new_session("u2net")

    image_exts = {'.jpg', '.jpeg', '.png'}
    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in image_exts)

    for p in paths:
        print(f"Обработка {p.name}...")

        # Читаем картинку через OpenCV
        img_bgr = cv2.imread(str(p))
        if img_bgr is None:
            continue

        # rembg ожидает картинку в формате RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Удаляем фон! На выходе получаем RGBA (с альфа-каналом)
        output_rgba = remove(img_rgb, session=session)

        # Сохраняем результат
        out_path = output_dir / f"{p.stem}_nobg.png"

        # Конвертируем обратно в BGR для сохранения через OpenCV
        output_bgr = cv2.cvtColor(output_rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(out_path), output_bgr)

    print(f"\nГотово! Изображения без фона сохранены в {output_dir}")


if __name__ == "__main__":
    # Укажите вашу папку с фото и куда сохранить результат
    process_folder('pict/e4', 'pict/e4_nobg')