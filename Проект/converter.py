import cv2
import torch
import numpy as np
import open3d as o3d
from pathlib import Path
from PIL import Image
from transformers import pipeline
import warnings
from rembg import remove, new_session
import copy

# Отключаем лишние предупреждения
warnings.filterwarnings("ignore")

path_to_picture = input("Введите путь к к папке с фотографиями (например: pict/e5) : ")

# ============================================================
# 0. ИНИЦИАЛИЗАЦИЯ МОДЕЛЕЙ
# ============================================================
print("Загрузка ZoeDepth (Intel/zoedepth-nyu-kitti)...")
device = 0 if torch.cuda.is_available() else -1
depth_pipe = pipeline(
    task="depth-estimation",
    model="Intel/zoedepth-nyu-kitti",
    device=device
)

print("Загрузка rembg (u2net)...")
session = new_session("u2net")


# ============================================================
# 1. ФУНКЦИИ ОБРАБОТКИ
# ============================================================
def get_metric_depth(img_rgb):
    """Возвращает карту глубины в МЕТРАХ."""
    pil_img = Image.fromarray(img_rgb)
    result = depth_pipe(pil_img)
    depth = result["predicted_depth"].squeeze().cpu().numpy()
    return depth


def depth_to_point_cloud_with_mask(img_bgr, depth_map, f_est):
    """
    Создает облако точек, используя маску от rembg.
    Включает дилатацию маски для сохранения краев.
    """
    h, w = depth_map.shape
    cx, cy = w / 2, h / 2

    # 1. Получаем маску объекта
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgba = remove(img_rgb, session=session)
    mask = rgba[:, :, 3] > 127

    # ДИЛАТАЦИЯ МАСКИ (расширяем на 5 пикселей, чтобы захватить края)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    # 2. Сетка координат и обратная проекция
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_map
    x = (u - cx) * z / f_est
    y = (v - cy) * z / f_est
    colors = img_rgb / 255.0

    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    colors = colors.reshape(-1, 3)

    # 3. Фильтрация
    mask_flat = mask.reshape(-1)
    z_flat = z.reshape(-1)

    # Объект + валидная глубина (от 0.1 до 5 метров)
    valid_z = (z_flat > 0.1) & (z_flat < 5.0)
    final_mask = mask_flat & valid_z

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[final_mask])
    pcd.colors = o3d.utility.Vector3dVector(colors[final_mask])

    # Прореживание и чистка от шума
    pcd = pcd.voxel_down_sample(voxel_size=0.01)  # 1 см
    if len(pcd.points) > 20:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    return pcd


def merge_point_clouds_improved(pcds):
    """
    Улучшенная сшивка: RANSAC (FPFH) для грубого выравнивания + ICP для точного.
    """
    if not pcds:
        return None

    # Берем первое облако за базу
    merged = copy.deepcopy(pcds[0])

    # Параметры для поиска признаков
    voxel_size = 0.02  # 2 см
    merged_down = merged.voxel_down_sample(voxel_size)
    merged_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    merged_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        merged_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))

    for i, target in enumerate(pcds[1:], start=1):
        print(f"\n  Сшивка облака {i} с базой...")

        target_down = target.voxel_down_sample(voxel_size)
        target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
        target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            target_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))

        # --- ЭТАП 1: ГРУБАЯ СШИВКА (RANSAC) ---
        distance_threshold = 0.1  # 5 см
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            target_down, merged_down, target_fpfh, merged_fpfh, True,
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            3, [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
            ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))

        print(f"    RANSAC Fitness: {result_ransac.fitness:.3f}")

        # Если RANSAC не нашел соответствий, используем единичную матрицу
        init_transformation = result_ransac.transformation if result_ransac.fitness > 0.1 else np.eye(4)

        # --- ЭТАП 2: ТОЧНАЯ СШИВКА (ICP) ---
        target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
        merged.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))

        reg = o3d.pipelines.registration.registration_icp(
            target, merged, max_correspondence_distance=0.05,
            init=init_transformation,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
        )

        print(f"    ICP Fitness: {reg.fitness:.3f}")
        print(f"    ICP Inlier RMSE: {reg.inlier_rmse:.4f} м")

        # Применяем трансформацию и объединяем
        target.transform(reg.transformation)
        merged = merged + target

        # Обновляем базу для следующей итерации
        merged = merged.voxel_down_sample(voxel_size=0.01)
        merged_down = merged.voxel_down_sample(voxel_size)
        merged_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
        merged_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            merged_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))

    return merged


# ============================================================
# 2. ГЛАВНЫЙ ПАЙПЛАЙН
# ============================================================
def run(dir_path):
    dir_path = Path(dir_path)
    image_exts = {'.jpg', '.jpeg', '.png'}
    paths = sorted(p for p in dir_path.iterdir() if p.suffix.lower() in image_exts)

    if not paths:
        print("В папке нет изображений.")
        return

    pcds = []
    for i, p in enumerate(paths):
        print(f"\nОбработка {p.name} ({i + 1}/{len(paths)})...")

        img = cv2.imread(str(p))
        if img is None:
            continue

        # --- ОПТИМИЗАЦИЯ И РАСЧЕТ ФОКУСНОГО РАССТОЯНИЯ ---
        original_w = img.shape[1]
        target_w = 1024
        target_h = int(img.shape[0] * (target_w / original_w))
        img = cv2.resize(img, (target_w, target_h))

        # Фокусное расстояние зависит от разрешения!
        # 500.0 - это примерное фокусное для ширины ~640px.
        # Масштабируем его под новое разрешение.
        f_original = 500.0
        f_est = f_original * (target_w / 640.0)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 1. Глубина
        print("  Оценка глубины...")
        depth = get_metric_depth(img_rgb)

        if depth.shape != (target_h, target_w):
            depth = cv2.resize(depth, (target_w, target_h))

        # 2. Облако точек
        pcd = depth_to_point_cloud_with_mask(img, depth, f_est=f_est)

        if len(pcd.points) == 0:
            print("  Не удалось создать облако (все точки отфильтрованы).")
            continue

        pcds.append(pcd)
        print(f"  Точек в облаке: {len(pcd.points)}")

        del depth, img, img_rgb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(pcds) < 2:
        print("\nНедостаточно облаков для сшивки.")
        return

    print("\n--- Сшивка облаков ---")
    final_pcd = merge_point_clouds_improved(pcds)

    if final_pcd is None:
        return

    print(f"\nИтоговое облако: {len(final_pcd.points)} точек")

    # Финальная чистка
    final_pcd, _ = final_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    out_path = dir_path / "merged_object_zoe.ply"
    o3d.io.write_point_cloud(str(out_path), final_pcd)
    print(f"Сохранено в {out_path}")

    # --- ВИЗУАЛИЗАЦИЯ С ОСВЕЩЕНИЕМ ---
    print("\nОткрытие визуализатора (закройте окно для выхода)...")
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Merged Object", width=1024, height=768)
    vis.add_geometry(final_pcd)

    # Настройки рендера, чтобы облако не было черным
    opt = vis.get_render_option()
    opt.light_on = True
    opt.background_color = np.asarray([0.8, 0.8, 0.8])  # Светло-серый фон
    opt.point_size = 2.0

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    run(path_to_picture)
