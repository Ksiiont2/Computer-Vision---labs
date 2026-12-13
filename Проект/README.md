# pict-to-3d — конвертация видео в 3D

Учебный проект: преобразование видео (или набора фотографий) в трёхмерную
точку/область. Пайплайн: **видео → кадры → глубина + маска объекта → 3D-облако → сшивка кадров в единую сцену**.

## Как это работает

```
видео ──video_to_img.py──▶ кадры (фильтр по размытию)
                              │
                              ├──bg_remove.py──▶ объект без фона (U²-Net)
                              │
                              └──converter.py──▶ глубина (ZoeDepth) + Open3D:
                                   • построение 3D-облака из кадра
                                   • сшивка кадров (RANSAC / ICP) в единую сцену
```

## Скрипты

| Файл | Назначение |
|------|-----------|
| `video_to_img.py` | Разбирает видео на кадры. Берёт каждый `frame_step`-й кадр и отбрасывает смазанные (дисперсия лапласиана < `blur_threshold`). |
| `converter.py` | Главный файл. Для каждого кадра: оценка глубины (ZoeDepth), удаление фона (rembg/U²-Net), построение 3D-облака (Open3D), сшивка кадров (RANSAC/ICP). |
| `bg_remove.py` | Пакетное удаление фона из папки с изображениями (U²-Net). Используется отдельно, «на всякий случай». |

## Установка

Проект запускался на **Python 3.12** в виртуальном окружении `J:\PyProject\.venv`.

```bash
# активировать окружение (Windows)
J:\PyProject\.venv\Scripts\activate

# зависимости
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install opencv-python numpy pillow open3d rembg transformers matplotlib scikit-image
```

Ключевые библиотеки:

- **torch 2.14 + CUDA 13** — вычисления на GPU
- **transformers 4.49** — модель глубины `Intel/zoedepth-nyu-kitti`
- **rembg 2.0.87** — сегментация объекта (U²-Net)
- **open3d 0.20** — 3D-облака, RANSAC/ICP
- **opencv-python 5.0** — чтение видео, фильтр по размытию

Модели (ZoeDepth, U²-Net) подтягиваются автоматически при первом запуске
и кэшируются в `~/.cache` (HuggingFace / rembg).

## Скрипт запускался на железе


| Компонент | Значение |
|-----------|----------|
| GPU | NVIDIA RTX 5060 Ti, 16 GB VRAM (CUDA) |
| RAM | 32 GB |
| CPU | AMD Ryzen 7 5800X |
| ОС / Python | Windows 10, Python 3.12 |

Запуск на GPU: `converter.py` автоматически выбирает CUDA, если она доступна
(`torch.cuda.is_available()`), иначе падает обратно на CPU (очень медленно).
16 GB VRAM достаточно для обработки кадров 1080p пачками; при больших
разрешениях уменьшайте `frame_step`/батч.

## Запуск

```bash
# 1. видео → кадры (каждый 10-й кадр, отсев смазанных)
python video_to_img.py

# 2. (опционально) пакетное удаление фона из папки pict/
python bg_remove.py

# 3. главный конвейер: глубина + 3D-облако + сшивка
python converter.py
```

## Результаты работы

- `depth_map_gray.png`, `depth_map_color.png` — пример карты глубины кадра.
- 3D-облака сохраняются в формате Open3D (`.ply` / сцена) и просматриваются в
  Open3D Visualizer.