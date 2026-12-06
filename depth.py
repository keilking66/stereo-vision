"""用已保存的双目标定参数计算离线照片或实时双摄画面的深度。"""

import argparse
import json
from copy import copy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np
import yaml

from demo import erp_pipeline as erp
from calibration_quality import calibration_quality


def read_parameters(path, first_label, second_label):
    first_text, second_text = path.read_text().split(second_label, 1)
    if not first_text.startswith(first_label):
        raise ValueError(f'无法识别标定文件格式：{path}')
    matrix = np.fromstring(first_text[len(first_label):], sep=' ').reshape(3, 3)
    vector = np.fromstring(second_text, sep=' ')
    return matrix, vector


def prepare_rectification(params, image_size, rectification='pinhole'):
    cameras = [read_parameters(params / f'camera{i}_intrinsics.dat', 'intrinsic:', 'distortion:')
               for i in range(2)]
    (r0, t0), (r1, t1) = [read_parameters(params / f'camera{i}_rot_trans.dat', 'R:', 'T:')
                          for i in range(2)]
    rotation = r1 @ r0.T
    translation = t1 - rotation @ t0
    (k0, d0), (k1, d1) = cameras
    rr0, rr1, p0, p1, q, _, _ = cv.stereoRectify(
        k0, d0, k1, d1, image_size, rotation, translation.reshape(3, 1),
        flags=cv.CALIB_ZERO_DISPARITY, alpha=-1,
    )
    if not np.isfinite(q).all() or p0[0, 0] <= 0:
        raise ValueError('标定参数未能生成有效的校正矩阵。')

    if rectification == 'erp':
        center = rr0 @ (-rotation.T @ translation)
        if abs(center[0]) < 1e-9 or np.abs(center[1:]).max() > 1e-6 * abs(center[0]):
            raise ValueError('ERP 当前要求校正后的基线沿 X 轴；纵向基线请用 --rectification pinhole。')
        grid = erp.choose_grid(image_size, p0[0, 0], (rr0, rr1))
        # 目标 ERP 像素 → 球面射线 → 原相机射线 → 带畸变的原图坐标。
        # 内外参与输出画幅不变时，两张映射表只需在启动时生成一次。
        mapped = [erp.erp_maps(grid, matrix, distortion, rr, image_size)
                  for (matrix, distortion), rr in zip(cameras, (rr0, rr1))]
        return ([(x, y) for x, y, _ in mapped], [inside for _, _, inside in mapped],
                erp.ErpReprojection(grid, float(center[0])), 0, int(np.sign(center[0])),
                float(np.linalg.norm(translation)))
    if rectification != 'pinhole':
        raise ValueError(f'不支持的校正投影：{rectification}')

    view_file = params / 'rectification_view.yaml'
    if view_file.is_file():
        view = yaml.safe_load(view_file.read_text(encoding='utf-8'))
        shift = np.asarray(view['shift_px'], dtype=float)
        if tuple(view['image_size']) != image_size or shift.shape != (2,) or not np.isfinite(shift).all():
            raise ValueError(f'校正画幅设置与当前分辨率不符或格式有误：{view_file}')
        # 两路使用同一个像素平移，视差保持一致。Q 先将坐标换回平移前的位置。
        p0[:2, 2] += shift
        p1[:2, 2] += shift
        to_original = np.eye(4)
        to_original[:2, 3] = -shift
        q = q @ to_original

    maps, masks = [], []
    width, height = image_size
    for (matrix, distortion), rr, projection in zip(cameras, (rr0, rr1), (p0, p1)):
        map_x, map_y = cv.initUndistortRectifyMap(
            matrix, distortion, rr, projection, image_size, cv.CV_32FC1,
        )
        maps.append((map_x, map_y))
        inside = (map_x >= 0) & (map_x < width - 1) & (map_y >= 0) & (map_y < height - 1)
        masks.append(inside)
    axis = int(np.argmax(np.abs(p1[:2, 3])))
    sign = int(-np.sign(p1[axis, 3]))
    return maps, masks, q, axis, sign, float(np.linalg.norm(translation))


def apply_rectification(images, maps):
    return [cv.remap(image, map_x, map_y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0)
            for image, (map_x, map_y) in zip(images, maps)]


def rectify_pair(images, params, image_size, rectification='pinhole'):
    maps, masks, geometry, axis, sign, baseline = prepare_rectification(params, image_size, rectification)
    return apply_rectification(images, maps), masks, geometry, axis, sign, baseline


def compute_disparity(reference, other, minimum, count, matchers=None, dense=False):
    # 在搜索方向留出虚拟边界，让 SGBM 能处理原本整段跳过的像素。
    pad_left = max(minimum + count, 0)
    pad_right = max(-minimum, 0)
    padded = [cv.copyMakeBorder(image, 0, 0, pad_left, pad_right, cv.BORDER_CONSTANT)
              for image in (reference, other)]
    key = (minimum, count, dense)
    if matchers is None:
        matchers = {}
    if key not in matchers:
        block = 9 if dense else 8
        channels = 3 if dense else 1
        matchers[key] = cv.StereoSGBM_create(
            minDisparity=minimum, numDisparities=count, blockSize=block,
            P1=8 * block**2 * channels, P2=32 * block**2 * channels,
            # 密集预览用下方显式的双向检查，避免在匹配器内部重复筛选。
            disp12MaxDiff=count if dense else 1,
            uniquenessRatio=6 if dense else 12,
            speckleWindowSize=0 if dense else 80, speckleRange=2,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
        )
    matcher = matchers[key]
    disparity = matcher.compute(*padded)
    return disparity[:, pad_left:pad_left + reference.shape[1]].astype(np.float32) / 16


def match_pair(images, masks, axis, sign, count, minimum=None, matchers=None, dense=False):
    # SGBM 沿图像行搜索。纵向视差先转置图像，匹配后转回原坐标。
    inputs = images if dense else [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in images]
    if axis == 1:
        inputs = [cv.transpose(image) for image in inputs]
        masks = [mask.T for mask in masks]
    if sign == 0:
        raise ValueError('标定参数的基线为零。')
    width = inputs[0].shape[1]
    if count is None:
        count = max(16, (width * 5 // 8) // 16 * 16)
    if count < 16 or count % 16 or count >= width:
        raise ValueError(f'视差搜索宽度须为小于 {width} 的 16 的正整数倍。')
    if minimum is None:
        minimum = 1 if sign > 0 else -count
    maximum = minimum + count - 1
    if minimum * sign <= 0 or maximum * sign <= 0 or max(abs(minimum), abs(maximum)) >= width:
        raise ValueError('整个视差范围须与标定方向一致，且视差绝对值须小于搜索方向的图像宽度。')

    disparity = compute_disparity(inputs[0], inputs[1], minimum, count, matchers, dense)
    reverse = compute_disparity(inputs[1], inputs[0], -maximum, count, matchers, dense)
    row, col = np.indices(disparity.shape)
    match_x = col - disparity
    match_col = np.clip(np.rint(match_x).astype(np.int32), 0, width - 1)
    # 只接受两张原图中真实存在的位置，并验证反向搜索能找到同一个点。
    valid = (disparity >= minimum) & (disparity <= maximum)
    valid &= masks[0] & (match_x >= 0) & (match_x <= width - 1)
    valid &= masks[1][row, match_col]
    reverse_at_match = reverse[row, match_col]
    valid &= (reverse_at_match >= -maximum) & (reverse_at_match <= -minimum)
    valid &= np.abs(disparity + reverse_at_match) <= 1.5
    if axis == 1:
        return disparity.T.copy(), valid.T, minimum, count
    return disparity, valid, minimum, count


def color_preview(data, valid, bounds, name=None):
    lower, upper = bounds
    scaled = np.zeros(data.shape, np.uint8)
    scaled[valid] = np.clip((data[valid] - lower) * 255 / max(upper - lower, 1e-6), 0, 255)
    preview = cv.applyColorMap(scaled, cv.COLORMAP_TURBO)
    preview[~valid] = 0
    if name:
        cv.rectangle(preview, (0, 0), (490, 42), (0, 0, 0), -1)
        cv.putText(preview, name, (12, 29), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return preview


def write_image(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f'无法保存 {path}')


def disparity_to_points(disparity, valid, geometry):
    # 原标定单位为厘米；ERP 使用角度三角化，针孔使用 Q，最后统一转为米。
    if isinstance(geometry, erp.ErpReprojection):
        points, distance = erp.disparity_to_points(disparity, geometry.grid, geometry.camera1_x_cm)
        valid &= np.isfinite(distance) & (distance > 0)
        points = (points / 100).astype(np.float32)
    else:
        points = cv.reprojectImageTo3D(disparity, geometry) / 100
    valid &= np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0)
    points[~valid] = np.nan
    return points


def disparity_to_depth(disparity, valid, geometry):
    return disparity_to_points(disparity, valid, geometry)[:, :, 2].copy()


def save_point_cloud(output, points, left_image, valid, max_depth=None):
    """导出有组织的米制 XYZ 和有效点的二进制 RGB PLY。"""
    np.save(output / 'points_m.npy', points)
    write_image(output / 'rectified_left.png', left_image)
    selected = valid & np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0)
    if max_depth is not None:
        selected &= points[:, :, 2] <= max_depth
    vertices = np.empty(int(selected.sum()), dtype=[
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ])
    for index, name in enumerate(('x', 'y', 'z')):
        vertices[name] = points[:, :, index][selected]
    for index, name in enumerate(('blue', 'green', 'red')):
        vertices[name] = left_image[:, :, index][selected]
    header = ('ply\nformat binary_little_endian 1.0\n'
              'comment units meter; frame rectified_camera0; x right y down z forward\n'
              f'element vertex {len(vertices)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with (output / 'point_cloud.ply').open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(vertices.tobytes())
    return len(vertices)


def save_numeric_results(args, output, rectified, disparity, valid, geometry, points, delta_ms=None):
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'depth_m.npy', points[:, :, 2])
    np.save(output / 'range_m.npy', np.linalg.norm(points, axis=2))
    np.save(output / 'disparity_px.npy', np.where(valid, disparity, np.nan))
    np.save(output / 'valid_mask.npy', valid)
    count = (save_point_cloud(output, points, rectified[0], valid, args.cloud_max_depth)
             if args.point_cloud else None)
    metadata = {
        'parameters': str(args.parameters.resolve()), 'config': str(args.config.resolve()),
        'matcher': args.matcher, 'live': args.live, 'pair': None if args.live else args.pair,
        'pairs_dir': None if args.live else str(args.pairs_dir.resolve()),
        'units': 'meter', 'coordinate_frame': 'rectified_camera0',
        'axes': 'x right, y down, z forward',
        'matching_size': list(disparity.shape[::-1]), 'valid_fraction': float(valid.mean()),
        'preview_matching_size': getattr(args, 'preview_matching_size', None),
        'driver_delta_ms': delta_ms, 'ply_point_count': count,
        'ply_max_depth_m': args.cloud_max_depth,
        'accuracy_status': 'not independently distance-validated',
    }
    if args.matcher == 'raft':
        metadata.update(raft_checkpoint=args.raft_checkpoint, raft_iterations=args.raft_iters,
                        raft_device=args.raft_device)
    if isinstance(geometry, erp.ErpReprojection):
        metadata.update(rectification='erp', erp_grid=asdict(geometry.grid),
                        camera1_x_cm=geometry.camera1_x_cm)
    else:
        metadata.update(rectification='pinhole', Q_cm=geometry.tolist())
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return count


def resize_for_matching(rectified, masks, geometry, axis, max_width):
    height, width = rectified[0].shape[:2]
    new_width = min(width, max_width)
    if new_width == width:
        return rectified, masks, geometry
    new_size = (new_width, max(1, round(height * new_width / width)))
    scale_x, scale_y = new_size[0] / width, new_size[1] / height
    if isinstance(geometry, erp.ErpReprojection):
        geometry = erp.ErpReprojection(geometry.grid.resized(new_width), geometry.camera1_x_cm)
    else:
        disparity_scale = (scale_x, scale_y)[axis]
        # OpenCV 缩放按像素中心取样。Q 使用原分辨率的坐标和视差单位。
        to_native = np.diag([1 / scale_x, 1 / scale_y, 1 / disparity_scale, 1.])
        to_native[:2, 3] = (0.5 / scale_x - 0.5, 0.5 / scale_y - 0.5)
        geometry = geometry @ to_native
    resized = [cv.resize(image, new_size, interpolation=cv.INTER_AREA) for image in rectified]
    resized_masks = [cv.resize(mask.astype(np.uint8), new_size, interpolation=cv.INTER_NEAREST) != 0
                     for mask in masks]
    return resized, resized_masks, geometry


def match_rectified(args, raft, rectified, masks, geometry, axis, sign, matchers):
    if args.dense_preview or raft is not None:
        max_width = args.raft_width if raft is not None else getattr(args, 'match_width', 480)
        rectified, masks, geometry = resize_for_matching(rectified, masks, geometry, axis, max_width)
    if raft is not None:
        disparity, valid = raft(rectified, masks, axis, sign)
        bounds = np.percentile(np.abs(disparity[valid]), [5, 95]) if not args.live and valid.any() else (0, 1)
        search_range = ''
    else:
        disparity, valid, minimum, count = match_pair(
            rectified, masks, axis, sign, args.num_disparities, args.min_disparity, matchers, args.dense_preview,
        )
        bounds = sorted((abs(minimum), abs(minimum + count - 1)))
        search_range = f'搜索视差 {minimum} 到 {minimum + count - 1} px\n'
    return rectified, masks, disparity, valid, geometry, bounds, search_range


def snapshot_matching_args(args, preview_width, save_width, sign,
                           preview_search_size=None, save_search_size=None):
    """提高保存分辨率时，显式指定的视差范围也按比例缩放。"""
    saved = copy(args)
    saved.dense_preview = True
    saved.match_width = save_width
    if args.num_disparities is not None or args.min_disparity is not None:
        preview_search_size = preview_search_size or preview_width
        save_search_size = save_search_size or save_width
        count = args.num_disparities
        if count is None:
            count = max(16, (preview_search_size * 5 // 8) // 16 * 16)
        minimum = args.min_disparity
        if minimum is None:
            minimum = 1 if sign > 0 else -count
        near, far = sorted((abs(minimum), abs(minimum + count - 1)))
        scale = save_search_size / preview_search_size
        near = max(1, int(np.floor(near * scale)))
        far = int(np.ceil(far * scale))
        count = max(16, int(np.ceil((far - near + 1) / 16)) * 16)
        # 16 像素对齐仍须满足搜索范围小于当前图像宽度。
        count = min(count, ((save_search_size - near) // 16) * 16)
        if count < 16:
            raise ValueError('保存分辨率过小，无法容纳缩放后的视差范围。')
        saved.num_disparities = count
        saved.min_disparity = near if sign > 0 else -(near + count - 1)
    return saved


class LiveDepthView:
    def __init__(self, window):
        self.window = window
        self.frame = None
        self.selected = None

    def show(self, panels, points, status):
        self.frame = (panels, points, status)
        self.draw()

    def draw(self, report_click=False):
        panels, points, status = self.frame
        canvas = cv.copyMakeBorder(panels, 0, 52, 0, 0, cv.BORDER_CONSTANT)
        height, width = points.shape[:2]
        label = 'Click a point to measure depth (Z) and distance (r)'
        if self.selected is not None:
            x, y = self.selected
            xyz = points[y, x]
            if np.isfinite(xyz).all():
                distance = np.linalg.norm(xyz)
                label = f'Z = {xyz[2]:.3f} m    r = {distance:.3f} m    ({x}, {y})'
                if report_click:
                    print(f'像素 ({x}, {y})  XYZ=({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}) m，'
                          f'前向深度 Z={xyz[2]:.4f} m，直线距离 r={distance:.4f} m', flush=True)
            else:
                label = f'No valid depth at ({x}, {y})'
                if report_click:
                    print(f'像素 ({x}, {y}) 无有效深度。', flush=True)
            for center in ((x, y), (width + x, y)):
                cv.drawMarker(canvas[:height], center, (0, 0, 0), cv.MARKER_CROSS, 15, 3)
                cv.drawMarker(canvas[:height], center, (255, 255, 255), cv.MARKER_CROSS, 15, 1)
        cv.putText(canvas, label, (8, height + 22), cv.FONT_HERSHEY_SIMPLEX, 0.56,
                   (255, 255, 255), 1, cv.LINE_AA)
        cv.putText(canvas, status, (8, height + 43), cv.FONT_HERSHEY_SIMPLEX, 0.48,
                   (200, 200, 200), 1, cv.LINE_AA)
        cv.imshow(self.window, canvas)

    def measure(self, event, x, y, flags, userdata):
        if event != cv.EVENT_LBUTTONDOWN or self.frame is None:
            return
        height, width = self.frame[1].shape[:2]
        if 0 <= x < width * 2 and 0 <= y < height:
            self.selected = (x % width, y)
            self.draw(report_click=True)


def live_preview(args, size, raft):
    import calib

    calib.parse_calibration_settings_file(args.config)
    maps, masks, geometry, axis, sign, _ = prepare_rectification(args.parameters, size, args.rectification)
    matchers = {}
    bounds = (0.5, 3.0)
    window = 'Live stereo depth'
    view = LiveDepthView(window)

    try:
        with calib.open_stereo_capture() as cameras:
            cv.namedWindow(window, cv.WINDOW_NORMAL)
            cv.resizeWindow(window, 1280, 420)
            cv.setMouseCallback(window, view.measure)
            print('左键点左图或深度图，窗口下方实时显示所选像素的 Z 和直线距离 r（米）。'
                  'S 保存，Q/Esc 退出。', flush=True)
            save_width = getattr(args, 'save_width', 0)
            if raft is None and args.dense_preview and save_width:
                print(f'S 保存时按最多 {min(save_width, size[0])} 像素宽重新匹配，期间预览短暂停顿。', flush=True)
            start = monotonic()
            while True:
                frames, delta_ms = cameras.read()
                if any(frame.shape[:2][::-1] != size for frame in frames):
                    raise RuntimeError('双摄实际分辨率与配置不一致。')
                rectified_full = apply_rectification(frames, maps)
                rectified, _, disparity, valid, frame_geometry, _, _ = match_rectified(
                    args, raft, rectified_full, masks, geometry, axis, sign, matchers,
                )
                points = disparity_to_points(disparity, valid, frame_geometry)
                depth = points[:, :, 2]
                now = monotonic()
                fps = 1 / max(now - start, 1e-6)
                start = now
                status = f'{fps:.1f} fps | {valid.mean():.1%} valid | dt {delta_ms:.1f} ms'
                preview = color_preview(depth, valid, bounds)
                view.show(np.hstack((rectified[0], preview)), points, status)
                key = cv.waitKey(1) & 0xFF
                if key in (ord('s'), ord('S')):
                    output = args.output / datetime.now().strftime('capture_%Y%m%d_%H%M%S_%f')
                    saved_args = copy(args)
                    saved_args.preview_matching_size = list(disparity.shape[::-1])
                    saved_images, saved_disparity, saved_valid = rectified, disparity, valid
                    saved_geometry, saved_points = frame_geometry, points
                    if (raft is None and args.dense_preview and save_width and
                            min(save_width, size[0]) != rectified[0].shape[1]):
                        print('正在用当前原始图对计算保存用深度…', flush=True)
                        target_width = min(save_width, size[0])
                        saved_args = snapshot_matching_args(saved_args, rectified[0].shape[1],
                                                            target_width, sign,
                                                            disparity.shape[1 - axis],
                                                            target_width if axis == 0 else
                                                            max(1, round(size[1] * target_width / size[0])))
                        # 复用本次已校正的原分辨率图像，绝不另取一帧或插值放大视差。
                        saved_images, _, saved_disparity, saved_valid, saved_geometry, _, _ = match_rectified(
                            saved_args, None, rectified_full, masks, geometry, axis, sign, {},
                        )
                        saved_points = disparity_to_points(saved_disparity, saved_valid, saved_geometry)
                    count = save_numeric_results(saved_args, output, saved_images, saved_disparity,
                                                 saved_valid, saved_geometry, saved_points, delta_ms)
                    for index, frame in enumerate(frames):
                        write_image(output / f'camera{index}_0.png', frame)
                    write_image(output / 'rectified.png', np.hstack(saved_images))
                    write_image(output / 'depth.png', color_preview(
                        saved_points[:, :, 2], saved_valid, bounds, f'Saved | {saved_valid.mean():.1%} valid'))
                    height, width = saved_disparity.shape
                    print(f'已保存：{output}，匹配分辨率 {width}×{height}' +
                          (f'，PLY 点数 {count}' if count is not None else ''), flush=True)
                if key in (27, ord('q'), ord('Q')):
                    break
                if cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=int, default=0, help='照片对编号')
    parser.add_argument('--live', action='store_true', help='从两台相机实时取帧并显示深度')
    parser.add_argument('--matcher', choices=('sgbm', 'raft'), default='sgbm', help='双目匹配算法')
    parser.add_argument('--rectification', choices=('erp', 'pinhole'), default='erp',
                        help='校正投影；默认 ERP 球面映射 + remap，pinhole 保留针孔模式')
    parser.add_argument('--raft-dir', type=Path,
                        help='RAFT-Stereo 原版仓库和权重所在目录')
    parser.add_argument('--raft-model', choices=('realtime', 'middlebury'), default='realtime',
                        help='RAFT-Stereo 官方权重，默认为 realtime')
    parser.add_argument('--raft-width', type=int, default=640, help='RAFT-Stereo 匹配宽度上限，默认 640')
    parser.add_argument('--raft-iters', type=int, help='视差迭代次数，realtime 默认 7，middlebury 默认 32')
    parser.add_argument('--dense-preview', action='store_true', help='启用密集 SGBM，宽度由 --match-width 决定；视差参数使用该分辨率')
    parser.add_argument('--match-width', type=int, default=480,
                        help='SGBM 密集匹配宽度上限，默认 480；须配合 --dense-preview')
    parser.add_argument('--save-width', type=int, default=1280,
                        help='实时 SGBM 密集模式按 S 时重算的宽度上限，默认 1280；0 沿用预览；RAFT 不适用')
    parser.add_argument('--config', type=Path, default=Path('calibration_settings.yaml'))
    parser.add_argument('--parameters', type=Path, default=Path('calibration_runs/run_qv_duiw4/camera_parameters'))
    parser.add_argument('--pairs-dir', type=Path, default=Path('calibration_runs/run_qv_duiw4/frames_pair'))
    parser.add_argument('--output', type=Path, default=Path('depth_output'))
    parser.add_argument('--num-disparities', type=int, help='视差搜索宽度，须为 16 的倍数')
    parser.add_argument('--min-disparity', type=int, help='有符号的视差搜索起点，默认根据标定方向选择')
    parser.add_argument('--point-cloud', action='store_true', help='额外保存米制 XYZ、左图和 RGB PLY；实时模式按 S 保存')
    parser.add_argument('--cloud-max-depth', type=float, help='PLY 的最大前向深度（米），不影响原始深度和 XYZ')
    args = parser.parse_args()
    if args.match_width < 128 or (args.save_width != 0 and args.save_width < 128):
        parser.error('--match-width 和 --save-width 须至少为 128；--save-width 可设为 0 沿用预览。')
    if args.cloud_max_depth is not None and (not np.isfinite(args.cloud_max_depth) or args.cloud_max_depth <= 0):
        parser.error('--cloud-max-depth 必须是有限正数。')
    settings = yaml.safe_load(args.config.read_text())
    size = (settings['frame_width'], settings['frame_height'])
    report_path = args.parameters / 'stereo_calibration.yaml'
    if args.live and not report_path.is_file():
        parser.error('实时深度需要包含误差统计的 stereo_calibration.yaml，请先完成本机标定。')
    if report_path.is_file():
        report = yaml.safe_load(report_path.read_text())
        if args.live:
            quality = calibration_quality(report)
            if not quality['passed']:
                parser.error('所选标定未通过基本质量检查：' + '；'.join(quality['reasons']))
        saved_settings = report['settings']
        if size != (saved_settings['frame_width'], saved_settings['frame_height']):
            parser.error('当前采集分辨率与所选标定参数不一致，请使用标定时的配置。')
        if args.live:
            for key in ('camera0', 'camera1', 'capture_fourcc', 'capture_fps'):
                if settings.get(key) != saved_settings.get(key):
                    parser.error(f'当前 {key} 与标定报告不一致，请核对相机顺序及采集设置。')
            # 白平衡只调整颜色。焦点等其他采集控制仍逐项与标定时比较。
            controls = settings.get('capture_controls') or {}
            saved_controls = saved_settings.get('capture_controls') or {}
            for key in (controls.keys() | saved_controls.keys()) - {'white_balance_automatic', 'white_balance_temperature'}:
                if controls.get(key) != saved_controls.get(key):
                    parser.error(f'当前 capture_controls.{key} 与标定报告不一致，请核对采集设置。')
    raft = None
    if args.matcher == 'raft':
        if args.min_disparity is not None or args.num_disparities is not None:
            parser.error('RAFT-Stereo 使用 --raft-width 调节输入大小。SGBM 参数须去掉。')
        if args.raft_width < 128 or (args.raft_iters is not None and args.raft_iters < 1):
            parser.error('--raft-width 至少为 128，--raft-iters 至少为 1。')
        from raft_matcher import RaftMatcher

        if args.raft_dir is None:
            local_raft = Path(__file__).resolve().parent / 'deployment'
            weight = local_raft / 'models' / f'raftstereo-{args.raft_model}.pth'
            args.raft_dir = local_raft if weight.is_file() else Path.home() / '.cache/stereo-raft'
        raft = RaftMatcher(args.raft_dir.resolve(), args.raft_iters, args.raft_model)
        args.raft_checkpoint = raft.checkpoint
        args.raft_iters = raft.iterations
        args.raft_device = str(raft.device)
        print(f'使用 RAFT-Stereo {args.raft_model}，推理设备 {raft.device}，'
              f'匹配宽度上限 {args.raft_width} px，迭代 {args.raft_iters} 次。', flush=True)
    if args.live:
        live_preview(args, size, raft)
        return
    images = []
    for i in range(2):
        path = args.pairs_dir / f'camera{i}_{args.pair}.png'
        image = cv.imread(str(path))
        if image is None or image.shape[:2][::-1] != size:
            raise ValueError(f'图片无法读取或分辨率和标定配置不一致：{path}')
        images.append(image)

    rectified, masks, geometry, axis, sign, baseline = rectify_pair(images, args.parameters, size, args.rectification)
    rectified, masks, disparity, valid, geometry, disparity_bounds, search_range = match_rectified(
        args, raft, rectified, masks, geometry, axis, sign, {},
    )
    size = rectified[0].shape[:2][::-1]
    points = disparity_to_points(disparity, valid, geometry)
    depth = points[:, :, 2]
    count = save_numeric_results(args, args.output, rectified, disparity, valid, geometry, points)
    guide = [image.copy() for image in rectified]
    for image in guide:
        for start in range(60, size[1 - axis], 80):
            if axis == 1:
                cv.line(image, (start, 0), (start, size[1] - 1), (0, 255, 0), 1)
            else:
                cv.line(image, (0, start), (size[0] - 1, start), (0, 255, 0), 1)
    write_image(args.output / 'rectified.png', np.vstack(guide) if axis == 1 else np.hstack(guide))
    write_image(args.output / 'disparity.png', color_preview(np.abs(disparity), valid, disparity_bounds))
    depth_bounds = np.percentile(depth[valid], [5, 95]) if valid.any() else (0, 1)
    write_image(args.output / 'depth.png', color_preview(depth, valid, depth_bounds,
                f'Depth: {depth_bounds[0]:.2f}-{depth_bounds[1]:.2f} m'))
    summary = (
        f'照片对 {args.pair}\n匹配方法 {args.matcher}\n标定基线 {baseline:.2f} cm\n'
        f'校正投影 {args.rectification}（cv2.remap）\n'
        f'匹配分辨率 {size[0]}×{size[1]}\n'
        f'视差幅值图色标 {disparity_bounds[0]:.1f}～{disparity_bounds[1]:.1f} px\n'
        f'校正视差方向 {"纵向" if axis else "横向"}\n'
        f'{search_range}'
        f'两路校正有效区域 {masks[0].mean():.1%} / {masks[1].mean():.1%}\n'
        f'通过左右一致性筛选的有效深度像素 {valid.mean():.1%}\n'
    )
    if valid.any():
        summary += f'有效深度中位数 {np.median(depth[valid]):.2f} m\n'
    if count is not None:
        summary += f'彩色 PLY 点数 {count}；单位米，坐标系为校正后的 camera0\n'
    summary += '按现有参数生成的估计值，尚未进行卷尺测距验证。\n'
    (args.output / 'results.txt').write_text(summary, encoding='utf-8')
    print(summary, end='')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, cv.error) as error:
        raise SystemExit(str(error))
