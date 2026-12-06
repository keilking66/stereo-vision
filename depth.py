"""用已保存的双目标定参数计算离线照片或实时双摄画面的深度。"""

import argparse
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np
import yaml


def read_parameters(path, first_label, second_label):
    first_text, second_text = path.read_text().split(second_label, 1)
    if not first_text.startswith(first_label):
        raise ValueError(f'无法识别标定文件格式：{path}')
    matrix = np.fromstring(first_text[len(first_label):], sep=' ').reshape(3, 3)
    vector = np.fromstring(second_text, sep=' ')
    return matrix, vector


def prepare_rectification(params, image_size):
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
    return [cv.remap(image, map_x, map_y, cv.INTER_LINEAR)
            for image, (map_x, map_y) in zip(images, maps)]


def rectify_pair(images, params, image_size):
    maps, masks, q, axis, sign, baseline = prepare_rectification(params, image_size)
    return apply_rectification(images, maps), masks, q, axis, sign, baseline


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


def color_preview(data, valid, bounds, name):
    lower, upper = bounds
    scaled = np.zeros(data.shape, np.uint8)
    scaled[valid] = np.clip((data[valid] - lower) * 255 / max(upper - lower, 1e-6), 0, 255)
    preview = cv.applyColorMap(scaled, cv.COLORMAP_TURBO)
    preview[~valid] = 0
    cv.rectangle(preview, (0, 0), (490, 42), (0, 0, 0), -1)
    cv.putText(preview, name, (12, 29), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return preview


def write_image(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f'无法保存 {path}')


def disparity_to_depth(disparity, valid, q):
    # 原标定单位为厘米。先用 Q 重投影，然后转为米。
    depth = cv.reprojectImageTo3D(disparity, q)[:, :, 2].copy() / 100
    valid &= np.isfinite(depth) & (depth > 0)
    depth[~valid] = np.nan
    return depth


def resize_for_matching(rectified, masks, q, axis, max_width):
    height, width = rectified[0].shape[:2]
    new_width = min(width, max_width)
    if new_width == width:
        return rectified, masks, q
    new_size = (new_width, max(1, round(height * new_width / width)))
    scale_x, scale_y = new_size[0] / width, new_size[1] / height
    disparity_scale = (scale_x, scale_y)[axis]
    # OpenCV 缩放按像素中心取样。Q 使用原分辨率的坐标和视差单位。
    to_native = np.diag([1 / scale_x, 1 / scale_y, 1 / disparity_scale, 1.])
    to_native[:2, 3] = (0.5 / scale_x - 0.5, 0.5 / scale_y - 0.5)
    resized = [cv.resize(image, new_size, interpolation=cv.INTER_AREA) for image in rectified]
    resized_masks = [cv.resize(mask.astype(np.uint8), new_size, interpolation=cv.INTER_NEAREST) != 0
                     for mask in masks]
    return resized, resized_masks, q @ to_native


def match_rectified(args, raft, rectified, masks, q, axis, sign, matchers):
    if args.dense_preview or raft is not None:
        max_width = args.raft_width if raft is not None else 480
        rectified, masks, q = resize_for_matching(rectified, masks, q, axis, max_width)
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
    return rectified, masks, disparity, valid, q, bounds, search_range


def live_preview(args, size, raft):
    import calib

    calib.parse_calibration_settings_file(args.config)
    maps, masks, q, axis, sign, _ = prepare_rectification(args.parameters, size)
    matchers = {}
    bounds = (0.5, 3.0)
    window = 'Live stereo depth'
    try:
        with calib.open_stereo_capture() as cameras:
            cv.namedWindow(window, cv.WINDOW_NORMAL)
            cv.resizeWindow(window, 1280, 420)
            print('实时深度预览已启动，按 Q 或 Esc 退出。', flush=True)
            start = monotonic()
            while True:
                frames, delta_ms = cameras.read()
                if any(frame.shape[:2][::-1] != size for frame in frames):
                    raise RuntimeError('双摄实际分辨率与配置不一致。')
                rectified = apply_rectification(frames, maps)
                rectified, _, disparity, valid, frame_q, _, _ = match_rectified(
                    args, raft, rectified, masks, q, axis, sign, matchers,
                )
                depth = disparity_to_depth(disparity, valid, frame_q)
                now = monotonic()
                fps = 1 / max(now - start, 1e-6)
                start = now
                preview = color_preview(depth, valid, bounds,
                                        f'{fps:.1f} fps | {valid.mean():.1%} valid | dt {delta_ms:.1f} ms')
                cv.imshow(window, np.hstack((rectified[0], preview)))
                if (cv.waitKey(1) & 0xFF) in (27, ord('q'), ord('Q')):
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
    parser.add_argument('--raft-dir', type=Path, default=Path.home() / '.cache/stereo-raft',
                        help='RAFT-Stereo 原版仓库和权重所在目录')
    parser.add_argument('--raft-width', type=int, default=480, help='RAFT-Stereo 匹配宽度上限')
    parser.add_argument('--dense-preview', action='store_true', help='在最多 480 像素宽的图上做密集匹配，视差参数使用该分辨率')
    parser.add_argument('--config', type=Path, default=Path('calibration_settings.yaml'))
    parser.add_argument('--parameters', type=Path, default=Path('calibration_runs/run_qv_duiw4/camera_parameters'))
    parser.add_argument('--pairs-dir', type=Path, default=Path('calibration_runs/run_qv_duiw4/frames_pair'))
    parser.add_argument('--output', type=Path, default=Path('depth_output'))
    parser.add_argument('--num-disparities', type=int, help='视差搜索宽度，须为 16 的倍数')
    parser.add_argument('--min-disparity', type=int, help='有符号的视差搜索起点，默认根据标定方向选择')
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    size = (settings['frame_width'], settings['frame_height'])
    raft = None
    if args.matcher == 'raft':
        if args.dense_preview or args.min_disparity is not None or args.num_disparities is not None:
            parser.error('RAFT-Stereo 使用 --raft-width 调节输入大小。SGBM 参数须去掉。')
        if args.raft_width < 128:
            parser.error('--raft-width 至少为 128。')
        from raft_matcher import RaftMatcher

        raft = RaftMatcher(args.raft_dir.resolve())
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

    rectified, masks, q, axis, sign, baseline = rectify_pair(images, args.parameters, size)
    rectified, masks, disparity, valid, q, disparity_bounds, search_range = match_rectified(
        args, raft, rectified, masks, q, axis, sign, {},
    )
    size = rectified[0].shape[:2][::-1]
    depth = disparity_to_depth(disparity, valid, q)

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'depth_m.npy', depth)
    guide = [image.copy() for image in rectified]
    for image in guide:
        for start in range(60, size[1 - axis], 80):
            if axis == 1:
                cv.line(image, (start, 0), (start, size[1] - 1), (0, 255, 0), 1)
            else:
                cv.line(image, (0, start), (size[0] - 1, start), (0, 255, 0), 1)
    write_image(args.output / 'rectified.png', np.vstack(guide) if axis == 1 else np.hstack(guide))
    write_image(args.output / 'disparity.png', color_preview(np.abs(disparity), valid, disparity_bounds,
                f'Disparity magnitude: {disparity_bounds[0]:.1f}-{disparity_bounds[1]:.1f} px'))
    depth_bounds = np.percentile(depth[valid], [5, 95]) if valid.any() else (0, 1)
    write_image(args.output / 'depth.png', color_preview(depth, valid, depth_bounds,
                f'Depth: {depth_bounds[0]:.2f}-{depth_bounds[1]:.2f} m'))
    summary = (
        f'照片对 {args.pair}\n匹配方法 {args.matcher}\n标定基线 {baseline:.2f} cm\n'
        f'匹配分辨率 {size[0]}×{size[1]}\n'
        f'校正视差方向 {"纵向" if axis else "横向"}\n'
        f'{search_range}'
        f'两路校正有效区域 {masks[0].mean():.1%} / {masks[1].mean():.1%}\n'
        f'通过左右一致性筛选的有效深度像素 {valid.mean():.1%}\n'
    )
    if valid.any():
        summary += f'有效深度中位数 {np.median(depth[valid]):.2f} m\n'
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
