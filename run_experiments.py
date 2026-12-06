"""Воспроизводит эксперименты отчёта. Запуск из каталога задания."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import calib3d as hw


DATA = Path('data')
OUT = Path('out')
SQUARE_M = 0.019


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Не удалось записать {path}')


def prepare_boards():
    folder = DATA / 'boards'
    folder.mkdir(exist_ok=True)
    for path in sorted((DATA / 'original_boards').glob('*.jpg')):
        image = hw.read_image(path)
        if image.shape[0] > image.shape[1]:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        image = cv2.resize(image, (1280, 960), interpolation=cv2.INTER_AREA)
        save_image(folder / path.with_suffix('.png').name, image)
    return folder


def camera_experiment():
    folder = prepare_boards()
    objects, images, size, names = hw.detect_board(folder, 7, 5, SQUARE_M)
    all_poses = hw.calibration_report(objects, images, size)
    clean = hw.calibration_report(objects, images, size, max_error=0.18)
    subset = hw.calibration_report(objects[::2], images[::2], size)
    save_json(OUT / 'calibration.json', dict(all=all_poses, clean=clean, alternate=subset))
    kept = dict(zip(clean['kept_indices'], clean['per_image_after_px']))
    with (OUT / 'per_image.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'rms_before_px', 'rms_after_px', 'kept'])
        for index, name in enumerate(names):
            writer.writerow([name, all_poses['per_image_before_px'][index], kept.get(index, ''), index in kept])
    K, distortion = np.array(clean['K']), np.array(clean['distortion'])
    image = hw.read_image(folder / names[0])
    corrected = cv2.undistort(image, K, distortion)
    save_image(OUT / 'undistort_comparison.jpg', np.hstack((image, corrected)))
    return K, distortion


def measure_frame(name, K, distortion, anchor_xy, endpoints=None, truth_m=None, distance=False):
    image = hw.read_image(DATA / 'measurement' / name)
    if distance:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    image = cv2.resize(image, (1280, 960), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (7, 5))
    if not found:
        raise ValueError(f'Шахматка не обнаружена на кадре {name}')
    objects = hw.board_points(7, 5, SQUARE_M)
    # Начало СК фиксируется по отмеченному углу исходного кадра.
    positions = corners.reshape(-1, 2)
    index = np.argmin(np.linalg.norm(positions - anchor_xy, axis=1))
    if index not in (0, 6, 28, 34):
        raise ValueError('Метка начала координат должна указывать на крайний внутренний угол')
    objects = objects - objects[index]
    ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
    if not ok:
        raise ValueError(f'Не удалось найти позу для {name}')
    origin_distance = float(np.linalg.norm(tvec))
    error = hw.reprojection_errors([objects], [corners], K, distortion, [rvec], [tvec])[0]
    result = dict(image=name, K=K.tolist(), distortion=distortion.ravel().tolist(),
                  rvec=rvec.ravel().tolist(), tvec_m=tvec.ravel().tolist(),
                  origin_pixel=positions[index].tolist(), board_origin_distance_m=origin_distance,
                  reprojection_rms_px=float(error))
    cv2.drawChessboardCorners(image, (7, 5), corners, True)
    cv2.circle(image, tuple(np.rint(positions[index]).astype(int)), 10, (0, 255, 255), 3)
    if distance:
        result.update(truth_distance_m=truth_m, distance_error_pct=100 * abs(origin_distance - truth_m) / truth_m)
    else:
        points = hw.plane_measure(endpoints, K, distortion, rvec, tvec)
        length = float(np.linalg.norm(points[1] - points[0]))
        result.update(pixels=endpoints, truth_length_m=truth_m, points_m=points.tolist(),
                      length_m=length, relative_error_pct=100 * abs(length - truth_m) / truth_m)
        for endpoint in endpoints:
            cv2.circle(image, tuple(endpoint), 9, (255, 0, 255), 3)
        cv2.line(image, tuple(endpoints[0]), tuple(endpoints[1]), (255, 0, 255), 2)
    stem = 'distance' if distance else 'pen'
    save_image(OUT / f'{stem}_annotated.jpg', image)
    save_json(OUT / f'{stem}.json', result)


def color_map(values, low, high):
    finite = np.isfinite(values)
    scaled = np.zeros(values.shape, np.uint8)
    scaled[finite] = np.rint(255 * np.clip((values[finite] - low) / (high - low), 0, 1))
    colored = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    colored[~finite] = 0
    return colored


def stereo_experiment():
    summaries = []
    for case in ('case1', 'case2', 'case3'):
        folder = Path('sample_data') / case
        out = OUT / case
        out.mkdir(exist_ok=True)
        left, right = (hw.read_image(folder / name) for name in ('left.png', 'right.png'))
        with np.load(folder / 'gt.npz', allow_pickle=False) as data:
            truth, valid, K = data['disparity'], data['valid'].astype(bool), data['K']
            baseline, doffs = float(data['baseline_m']), float(data['doffs'])
        gt_depth = hw.stereo_depth(np.where(valid, truth, np.nan), K[0, 0], baseline, doffs)
        y, x = np.indices(truth.shape, dtype=np.float32)
        aligned = cv2.remap(right, x - truth.astype(np.float32), y, cv2.INTER_LINEAR)
        alignment_mad = float(np.abs(aligned.astype(float) - left)[valid].mean())
        low, high = float(np.nanmin(gt_depth)), float(np.nanmax(gt_depth))
        margin = max((high - low) * 0.05, 0.1)
        for num, block in ((32, 3), (32, 5), (48, 5), (32, 9)):
            disp = hw.sgbm(left, right, num, block)
            depth = hw.stereo_depth(disp, K[0, 0], baseline, doffs)
            roi = valid.copy()
            roi[:truth.shape[0] // 4] = False
            roi[3 * truth.shape[0] // 4:] = False
            roi[:, :truth.shape[1] // 2] = False
            shared = roi & np.isfinite(depth)
            summary = hw.disparity_metrics(disp, truth, valid)
            summary.update(case=case, num_disparities=num, block_size=block,
                           P1=24 * block ** 2, P2=96 * block ** 2,
                           rectified_gt_warp_mae=alignment_mad,
                           roi_coverage_pct=float(100 * shared.sum() / roi.sum()),
                           roi_gt_mean_m=float(gt_depth[roi].mean()),
                           roi_estimate_mean_m=float(depth[shared].mean()) if shared.any() else None,
                           roi_depth_mae_m=float(np.abs(depth[shared] - gt_depth[shared]).mean()) if shared.any() else None)
            summaries.append(summary)
            if (num, block) == (32, 5):
                save_json(out / 'metrics.json', summary)
                np.savez_compressed(out / 'result.npz', disparity=disp, depth_m=depth)
                save_image(out / 'disparity.png', color_map(disp, 0, num))
                save_image(out / 'depth.png', color_map(depth, low - margin, high + margin))
                save_image(out / 'depth_gt.png', color_map(gt_depth, low - margin, high + margin))
                save_image(out / 'gt_mask.png', valid.astype(np.uint8) * 255)
                save_image(out / 'coverage.png', np.isfinite(depth).astype(np.uint8) * 255)
                hw.write_ply(out / 'cloud.ply', hw.point_cloud(depth, K), left)
    save_json(OUT / 'stereo_comparison.json', summaries)


def main():
    cv2.setNumThreads(3)
    OUT.mkdir(exist_ok=True)
    K, distortion = camera_experiment()
    measure_frame('5-00_1795698971222.jpg', K, distortion,
                  anchor_xy=(169, 304), endpoints=[[743, 41], [1140, 672]], truth_m=0.152)
    measure_frame('distance.jpg', K, distortion, anchor_xy=(778, 132), truth_m=0.210, distance=True)
    stereo_experiment()


if __name__ == '__main__':
    main()
