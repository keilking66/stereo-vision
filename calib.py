import argparse
from pathlib import Path
from contextlib import ExitStack
import tempfile

import cv2 as cv
import glob
import numpy as np
import sys
from scipy import linalg
import yaml
import os
from calibration_quality import calibration_quality, activate_calibration

# 保存从 calibration_settings.yaml 读取的标定配置。
calibration_settings = {}

# 默认 30 次会使强畸变、离轴图像的内参尚未收敛就停止。
# 保留默认畸变模型（自由拟合 k3），只延长优化并设置明确的停止精度。
CALIBRATION_CRITERIA = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 200, 1e-9)

# 给定两个投影矩阵 P1、P2 和同一物点在两幅图中的像素坐标，通过三角测量求出三维点。
def DLT(P1, P2, point1, point2):

    A = [point1[1]*P1[2,:] - P1[1,:],
         P1[0,:] - point1[0]*P1[2,:],
         point2[1]*P2[2,:] - P2[1,:],
         P2[0,:] - point2[0]*P2[2,:]
        ]
    A = np.array(A).reshape((4,4))

    B = A.transpose() @ A
    U, s, Vh = linalg.svd(B, full_matrices = False)

    #print('Triangulated point: ')
    #print(Vh[3,0:3]/Vh[3,3])
    return Vh[3,0:3]/Vh[3,3]


# 打开并读取 calibration_settings.yaml 配置文件。
def parse_calibration_settings_file(filename):
    
    global calibration_settings

    if not os.path.exists(filename):
        print('File does not exist:', filename)
        quit()
    
    print('Using for calibration settings: ', filename)

    with open(filename) as f:
        calibration_settings = yaml.safe_load(f)

    # 检查配置里是否包含 camera0，初步确认加载了正确的文件。
    if 'camera0' not in calibration_settings.keys():
        print('camera0 key was not found in the settings file. Check if correct calibration_settings.yaml file was passed')
        quit()


def open_camera(camera_name):
    """按同一套参数打开标定和预览用的相机。"""
    device = calibration_settings[camera_name]
    width = calibration_settings['frame_width']
    height = calibration_settings['frame_height']
    fourcc = calibration_settings.get('capture_fourcc')
    fps = calibration_settings.get('capture_fps')

    # 显式指定传输格式或帧率时，使用 Linux V4L2 与相机协商。
    capture_properties = []
    if fourcc is not None:
        if not isinstance(fourcc, str) or len(fourcc) != 4 or not fourcc.isascii():
            raise ValueError('capture_fourcc 须为四个 ASCII 字符，例如 MJPG。')
        capture_properties.append((cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*fourcc)))
    capture_properties.extend(((cv.CAP_PROP_FRAME_WIDTH, width), (cv.CAP_PROP_FRAME_HEIGHT, height)))
    if fps is not None:
        if type(fps) not in (int, float) or not np.isfinite(fps) or fps <= 0:
            raise ValueError('capture_fps 须为大于 0 的数字。')
        capture_properties.append((cv.CAP_PROP_FPS, fps))

    explicit_mode = fourcc is not None or fps is not None
    backend = cv.CAP_V4L2 if explicit_mode else cv.CAP_ANY
    camera = cv.VideoCapture(device, backend)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f'无法打开 {camera_name}（设备 {device}）。')

    for prop, value in capture_properties:
        camera.set(prop, value)

    if explicit_mode and any(abs(camera.get(prop) - value) > 0.05 for prop, value in capture_properties):
        actual_width = int(camera.get(cv.CAP_PROP_FRAME_WIDTH))
        actual_height = int(camera.get(cv.CAP_PROP_FRAME_HEIGHT))
        actual_fps = camera.get(cv.CAP_PROP_FPS)
        actual_fourcc = int(camera.get(cv.CAP_PROP_FOURCC)).to_bytes(4, 'little', signed=True)
        camera.release()
        requested = f'{width}×{height}，格式 {fourcc or "自动"}，帧率 {fps or "自动"}'
        actual = f'{actual_width}×{actual_height}，格式 {actual_fourcc.decode("ascii", "replace")!r}，帧率 {actual_fps:g}'
        raise RuntimeError(f'{camera_name}（设备 {device}）未能使用请求的采集模式。请求 {requested}，实际 {actual}。')

    controls = calibration_settings.get('capture_controls')
    if controls:
        from stereo_capture import set_camera_controls

        try:
            set_camera_controls(device, controls)
        except (OSError, RuntimeError, ValueError):
            camera.release()
            raise
    return camera


def open_stereo_capture(camera_names=('camera0', 'camera1')):
    from stereo_capture import StereoCapture

    return StereoCapture(open_camera, camera_names, calibration_settings.get('capture_max_delta_ms', 18))


def capture_calibration_images(camera_names, output_dir):
    """按 S 保存当前照片，按 Q 结束本轮采集。"""
    pattern_size, _, flags = calibration_pattern()
    view_resize = calibration_settings['view_resize']
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    with ExitStack() as resources:
        resources.callback(cv.destroyAllWindows)
        stereo = resources.enter_context(open_stereo_capture(camera_names)) if len(camera_names) == 2 else None
        if stereo is None:
            camera = open_camera(camera_names[0])
            resources.callback(camera.release)
        while True:
            if stereo is None:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError('相机图像读取失败。')
                frames, timing = [frame], ''
            else:
                frames, delta_ms = stereo.read()
                timing = f'  Delta: {delta_ms:.1f} ms'

            for name, frame in zip(camera_names, frames):
                found, centers = cv.findCirclesGrid(cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                                                    pattern_size, flags=flags)
                drawing = frame.copy()
                if found:
                    draw_circle_centers(drawing, centers)
                preview = cv.resize(drawing, None, fx=1 / view_resize, fy=1 / view_resize)
                cv.putText(preview, f'{name}  Saved: {saved_count}  S: save  Q: finish{timing}',
                           (15, 26), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                status = 'Grid detected' if found else 'Grid not found'
                color = (0, 255, 0) if found else (0, 0, 255)
                cv.putText(preview, status, (15, 56), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv.imshow(name, preview)
            key = cv.waitKey(1) & 0xFF
            if key == 27:
                raise KeyboardInterrupt
            if key in (ord('q'), ord('Q')):
                break
            if key not in (ord('s'), ord('S')):
                continue

            # 先编码整组图，再写入磁盘。新一轮采集会使用独立目录。
            images = []
            for name, frame in zip(camera_names, frames):
                ok, encoded = cv.imencode('.png', frame)
                if not ok:
                    raise RuntimeError(f'{name} 图片编码失败。')
                images.append((output_dir / f'{name}_{saved_count}.png', encoded))
            written = []
            try:
                for filename, encoded in images:
                    with filename.open('xb') as output:
                        written.append(filename)
                        output.write(encoded.tobytes())
            except OSError:
                for filename in written:
                    filename.unlink()
                raise
            saved_count += 1
            print(f'本阶段已保存 {saved_count} 次。{timing}', flush=True)


def save_frames_single_camera(camera_name, output_dir='frames'):
    capture_calibration_images((camera_name,), output_dir)


def save_frames_two_cams(camera0_name, camera1_name, output_dir='frames_pair'):
    capture_calibration_images((camera0_name, camera1_name), output_dir)


def calibration_pattern():
    """返回点阵尺寸、按检测顺序排列的物点，以及圆点检测模式。"""
    layout = calibration_settings.get('circle_grid_layout')
    if layout not in ('symmetric', 'asymmetric'):
        raise ValueError('请将 circle_grid_layout 填为 symmetric（整齐）或 asymmetric（错行）。')
    width = calibration_settings.get('circle_grid_columns')
    height = calibration_settings.get('circle_grid_rows')
    if any(type(count) is not int or count < 2 for count in (width, height)):
        raise ValueError('请填写 circle_grid_columns 和 circle_grid_rows，两项都须为至少 2 的整数。')
    column_spacing = calibration_settings.get('circle_grid_column_spacing_cm')
    row_spacing = calibration_settings.get('circle_grid_row_spacing_cm')
    if any(type(spacing) not in (int, float) or not np.isfinite(spacing) or spacing <= 0
           for spacing in (column_spacing, row_spacing)):
        raise ValueError('请填写实测的黑点板横向点距和行距，单位为厘米，且须大于 0。')

    rows, columns = np.indices((height, width), dtype=np.float32)
    circle_flags = cv.CALIB_CB_SYMMETRIC_GRID
    if layout == 'asymmetric':
        # 每隔一行沿横向错开半个同排点距。
        columns += (rows % 2) / 2
        circle_flags = cv.CALIB_CB_ASYMMETRIC_GRID
    objp = np.zeros((width * height, 3), dtype=np.float32)
    objp[:, 0] = columns.ravel() * column_spacing
    objp[:, 1] = rows.ravel() * row_spacing
    return (width, height), objp, circle_flags


def draw_circle_centers(frame, centers):
    for center in np.rint(centers.reshape(-1, 2)).astype(np.int32):
        cv.circle(frame, tuple(center), 4, (0, 255, 0), 1, cv.LINE_AA)


def read_board_view(filename, pattern_size, flags):
    image = cv.imread(str(filename))
    expected_size = (calibration_settings['frame_width'], calibration_settings['frame_height'])
    if image is None or image.shape[1::-1] != expected_size:
        print(f'跳过 {filename}，图片无法读取或分辨率不符。')
        return None, None
    found, centers = cv.findCirclesGrid(cv.cvtColor(image, cv.COLOR_BGR2GRAY),
                                      pattern_size, flags=flags)
    if not found:
        print(f'跳过 {filename}，未识别到完整点阵。')
        return image, None
    return image, centers


def review_board_views(views, sample_label=''):
    for index, (image, centers) in enumerate(views):
        if centers is not None:
            draw_circle_centers(image, centers)
            x, y = np.rint(centers[0, 0]).astype(int)
            cv.putText(image, 'O', (x + 5, y - 4), cv.FONT_HERSHEY_SIMPLEX, 0.7,
                       (0, 0, 255), 2)
        status = 'Grid detected' if centers is not None else 'Grid not found'
        cv.putText(image, f'{status}  |  Enter: continue  S: skip', (15, 24),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv.putText(image, sample_label, (15, 52),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv.imshow(f'Calibration sample {index}', image)
    key = cv.waitKey(0) & 0xFF
    if key in (ord('q'), 27):
        raise KeyboardInterrupt
    return key not in (ord('s'), ord('S'))


def calibrate_camera_for_intrinsic_parameters(images_prefix, review=True):
    pattern_size, objp, flags = calibration_pattern()
    images_names = sorted(glob.glob(images_prefix), key=lambda name: Path(name).stem.split('_', 1)[-1].zfill(12))
    accepted = []
    for index, filename in enumerate(images_names, start=1):
        image, centers = read_board_view(filename, pattern_size, flags)
        if review and image is not None:
            label = f'{Path(filename).name}  |  {index}/{len(images_names)}'
            if not review_board_views([(image, centers)], sample_label=label):
                continue
        if centers is not None:
            accepted.append((filename, centers))
    if review:
        cv.destroyAllWindows()
    if len(accepted) < 3:
        raise ValueError(f'{images_prefix} 只有 {len(accepted)} 张有效图，单目标定至少需要 3 个不同姿态。')

    image_size = (calibration_settings['frame_width'], calibration_settings['frame_height'])
    image_points = [centers for _, centers in accepted]
    print(f'{Path(images_prefix).name} 正在用 {len(accepted)} 张照片计算内参。', flush=True)
    # 继续使用 OpenCV 默认模型，但不能依赖默认的 30 次迭代上限。
    rms, matrix, distortion, rotations, translations = cv.calibrateCamera(
        [objp] * len(accepted), image_points, image_size, None, None,
        criteria=CALIBRATION_CRITERIA,
    )
    sample_errors = {}
    for (filename, centers), rotation, translation in zip(accepted, rotations, translations):
        projected, _ = cv.projectPoints(objp, rotation, translation, matrix, distortion)
        error = np.linalg.norm((projected - centers).reshape(-1, 2), axis=1)
        sample_errors[Path(filename).name] = float(np.mean(error))
    mean_error = float(np.mean(list(sample_errors.values())))
    board_width = float(np.median([np.ptp(centers[:, 0, 0]) for centers in image_points]))
    print(f'{images_prefix}：使用 {len(accepted)}/{len(images_names)} 张，'
          f'重投影 RMS {rms:.3f} px，平均 {mean_error:.3f} px，点阵宽度中位数 {board_width:.0f} px。')
    return matrix, distortion, {
        'accepted_images': len(accepted),
        'total_images': len(images_names),
        'rms_px': float(rms),
        'mean_reprojection_px': mean_error,
        'median_grid_width_px': board_width,
        'solver_criteria': {'max_iterations': CALIBRATION_CRITERIA[1], 'epsilon': CALIBRATION_CRITERIA[2]},
        'per_image_mean_px': sample_errors,
    }


# 把相机内参和畸变系数保存到文件。
def save_camera_intrinsics(camera_matrix, distortion_coefs, camera_name, output_dir='camera_parameters'):

    # 按需创建 camera_parameters 文件夹。
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    out_filename = os.path.join(output_dir, camera_name + '_intrinsics.dat')
    outf = open(out_filename, 'w')

    outf.write('intrinsic:\n')
    for l in camera_matrix:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')

    outf.write('distortion:\n')
    for en in distortion_coefs[0]:
        outf.write(str(en) + ' ')
    outf.write('\n')


def stereo_calibrate(mtx0, dist0, mtx1, dist1, frames_prefix_c0, frames_prefix_c1, review=True):
    pattern_size, objp, flags = calibration_pattern()
    image_size = (calibration_settings['frame_width'], calibration_settings['frame_height'])
    left_files = {Path(name).stem.split('_', 1)[-1]: name for name in glob.glob(frames_prefix_c0)}
    right_files = {Path(name).stem.split('_', 1)[-1]: name for name in glob.glob(frames_prefix_c1)}
    matched = sorted(left_files.keys() & right_files.keys(), key=lambda index: index.zfill(12))
    missing = sorted(left_files.keys() ^ right_files.keys())
    if missing:
        print(f'跳过缺少另一边照片的编号：{", ".join(missing)}')
    accepted = []
    for ordinal, index in enumerate(matched, start=1):
        left, left_centers = read_board_view(left_files[index], pattern_size, flags)
        right, right_centers = read_board_view(right_files[index], pattern_size, flags)
        if left_centers is None or right_centers is None:
            continue
        label = f'Pair {index}  |  {ordinal}/{len(matched)}'
        if not review or review_board_views([(left, left_centers), (right, right_centers)],
                                            sample_label=label):
            accepted.append((index, left_centers, right_centers))
    if review:
        cv.destroyAllWindows()
    if len(accepted) < 2:
        raise ValueError(f'只有 {len(accepted)} 对有效照片，至少需要 2 对才能比较校正效果。')

    left_points = [left for _, left, _ in accepted]
    right_points = [right for _, _, right in accepted]
    print(f'正在用 {len(accepted)} 对照片计算双目外参。', flush=True)
    rms, _, _, _, _, rotation, translation, _, _ = cv.stereoCalibrate(
        [objp] * len(accepted), left_points, right_points,
        mtx0, dist0, mtx1, dist1, image_size, criteria=CALIBRATION_CRITERIA, flags=cv.CALIB_FIX_INTRINSIC,
    )
    left_rotation, right_rotation, left_projection, right_projection, Q, _, _ = cv.stereoRectify(
        mtx0, dist0, mtx1, dist1, image_size, rotation, translation,
        flags=cv.CALIB_ZERO_DISPARITY,
    )
    vertical = abs(right_projection[1, 3]) > abs(right_projection[0, 3])
    alignment_axis = 0 if vertical else 1
    pair_errors = {}
    common_points = 0
    for index, left, right in accepted:
        left_rectified = cv.undistortPoints(left, mtx0, dist0, R=left_rotation, P=left_projection)
        right_rectified = cv.undistortPoints(right, mtx1, dist1, R=right_rotation, P=right_projection)
        pair_errors[index] = np.abs(left_rectified[:, 0, alignment_axis] -
                                    right_rectified[:, 0, alignment_axis])
        in_both = ((left_rectified >= 0) & (left_rectified < image_size) &
                   (right_rectified >= 0) & (right_rectified < image_size))
        common_points += int(np.count_nonzero(in_both.all(axis=2)))
    median, p95 = np.percentile(np.concatenate(list(pair_errors.values())), [50, 95])
    baseline = float(np.linalg.norm(translation))
    print(f'双目：使用 {len(accepted)}/{len(matched)} 对，RMS {rms:.3f} px，'
          f'校正对齐误差中位数 {median:.2f} px、95 分位 {p95:.2f} px，基线 {baseline:.2f} cm。')
    total_points = len(accepted) * len(objp)
    print(f'校正后同时留在两张图里的圆心：{common_points}/{total_points}。')
    return rotation, translation, {
        'accepted_pairs': len(accepted),
        'matched_pairs': len(matched),
        'rms_px': float(rms),
        'baseline_cm': baseline,
        'solver_criteria': {'max_iterations': CALIBRATION_CRITERIA[1], 'epsilon': CALIBRATION_CRITERIA[2]},
        'disparity_axis': 'y' if vertical else 'x',
        'rectified_alignment_median_px': float(median),
        'rectified_alignment_p95_px': float(p95),
        'rectified_common_point_count': common_points,
        'total_point_count': total_points,
        'per_pair_alignment_median_px': {index: float(np.median(err)) for index, err in pair_errors.items()},
        'rectification': {
            'R0': left_rotation.tolist(), 'R1': right_rotation.tolist(),
            'P0': left_projection.tolist(), 'P1': right_projection.tolist(), 'Q': Q.tolist(),
        },
    }


# 把旋转矩阵 R 和平移向量 T 合成齐次变换矩阵。
def _make_homogeneous_rep_matrix(R, t):
    P = np.zeros((4,4))
    P[:3,:3] = R
    P[:3, 3] = t.reshape(3)
    P[3,3] = 1
 
    return P
# 用相机内参和外参构造投影矩阵。
def get_projection_matrix(cmtx, R, T):
    P = cmtx @ _make_homogeneous_rep_matrix(R, T)[:3,:]
    return P

# 在两路实时画面上投影一组向前移动的坐标轴，目视检查标定结果。
def check_calibration(camera0_name, camera0_data, camera1_name, camera1_data, _zshift = 50.):
    
    cmtx0 = np.array(camera0_data[0])
    dist0 = np.array(camera0_data[1])
    R0 = np.array(camera0_data[2])
    T0 = np.array(camera0_data[3])
    cmtx1 = np.array(camera1_data[0])
    dist1 = np.array(camera1_data[1])
    R1 = np.array(camera1_data[2])
    T1 = np.array(camera1_data[3])

    P0 = get_projection_matrix(cmtx0, R0, T0)
    P1 = get_projection_matrix(cmtx1, R1, T1)

    # 用原点和三个单位向量定义三维坐标轴。
    coordinate_points = np.array([[0.,0.,0.],
                                  [1.,0.,0.],
                                  [0.,1.,0.],
                                  [0.,0.,1.]])
    z_shift = np.array([0.,0.,_zshift]).reshape((1, 3))
    # 放大坐标轴，然后沿 Z 轴平移。
    draw_axes_points = 5 * coordinate_points + z_shift

    # 手动将三维点投影到两台相机的画面，也可用 cv.projectPoints() 完成投影。
    # 这里用齐次坐标表示三维点。
    pixel_points_camera0 = []
    pixel_points_camera1 = []
    for _p in draw_axes_points:
        X = np.array([_p[0], _p[1], _p[2], 1.])
        
        # 投影到相机 0。
        uv = P0 @ X
        uv = np.array([uv[0], uv[1]])/uv[2]
        pixel_points_camera0.append(uv)

        # 投影到相机 1。
        uv = P1 @ X
        uv = np.array([uv[0], uv[1]])/uv[2]
        pixel_points_camera1.append(uv)

    # 分别保存两幅图里的像素坐标，格式为 (x, y)。
    pixel_points_camera0 = np.array(pixel_points_camera0)
    pixel_points_camera1 = np.array(pixel_points_camera1)

    try:
        with open_stereo_capture((camera0_name, camera1_name)) as cameras:
            while True:
                frames, _ = cameras.read()
                for i, (frame, points) in enumerate(zip(frames, (pixel_points_camera0, pixel_points_camera1))):
                    # X、Y、Z 轴依次用红、绿、蓝显示。
                    origin, *ends = points.astype(np.int32)
                    for color, end in zip(((0, 0, 255), (0, 255, 0), (255, 0, 0)), ends):
                        cv.line(frame, origin, end, color, 2)
                    cv.imshow(f'frame{i}', frame)
                if cv.waitKey(1) == 27:
                    break
    finally:
        cv.destroyAllWindows()

def get_world_space_origin(cmtx, dist, img_path):

    frame = cv.imread(img_path, 1)

    pattern_size, objp, circle_flags = calibration_pattern()

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    ret, centers = cv.findCirclesGrid(gray, pattern_size, flags=circle_flags)
    if not ret:
        raise ValueError(f'无法识别完整点阵，请换一张标定图：{img_path}')

    draw_circle_centers(frame, centers)
    cv.putText(frame, "If you don't see detected points, try with a different image", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
    cv.imshow('img', frame)
    cv.waitKey(0)

    ret, rvec, tvec = cv.solvePnP(objp, centers, cmtx, dist)
    R, _  = cv.Rodrigues(rvec) # rvec 是旋转的罗德里格斯向量表示，这里将它转换成旋转矩阵。

    return R, tvec

def get_cam1_to_world_transforms(cmtx0, dist0, R_W0, T_W0, 
                                 cmtx1, dist1, R_01, T_01,
                                 image_path0,
                                 image_path1):

    frame0 = cv.imread(image_path0, 1)
    frame1 = cv.imread(image_path1, 1)

    unitv_points = 5 * np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype = 'float32').reshape((4,1,3))
    # 用红、绿、蓝依次表示 X、Y、Z 轴，颜色元组按 OpenCV 的 BGR 顺序写。
    colors = [(0,0,255), (0,255,0), (255,0,0)]

    # 把世界坐标系的原点和坐标轴投影到相机 0 的画面。
    points, _ = cv.projectPoints(unitv_points, R_W0, T_W0, cmtx0, dist0)
    points = points.reshape((4,2)).astype(np.int32)
    origin = tuple(points[0])
    for col, _p in zip(colors, points[1:]):
        _p = tuple(_p.astype(np.int32))
        cv.line(frame0, origin, _p, col, 2)

    # 先求世界坐标系到相机 1 的变换，再把坐标轴投影到相机 1 的画面。
    R_W1 = R_01 @ R_W0
    T_W1 = R_01 @ T_W0 + T_01
    points, _ = cv.projectPoints(unitv_points, R_W1, T_W1, cmtx1, dist1)
    points = points.reshape((4,2)).astype(np.int32)
    origin = tuple(points[0])
    for col, _p in zip(colors, points[1:]):
        _p = tuple(_p.astype(np.int32))
        cv.line(frame1, origin, _p, col, 2)

    cv.imshow('frame0', frame0)
    cv.imshow('frame1', frame1)
    cv.waitKey(0)

    return R_W1, T_W1


def save_extrinsic_calibration_parameters(R0, T0, R1, T1, prefix='', output_dir='camera_parameters'):
    
    # 按需创建 camera_parameters 文件夹。
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    camera0_rot_trans_filename = os.path.join(output_dir, prefix + 'camera0_rot_trans.dat')
    outf = open(camera0_rot_trans_filename, 'w')

    outf.write('R:\n')
    for l in R0:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')

    outf.write('T:\n')
    for l in T0:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')
    outf.close()

    # 默认流程里的相机 1 外参 R1、T1 来自双目标定。
    camera1_rot_trans_filename = os.path.join(output_dir, prefix + 'camera1_rot_trans.dat')
    outf = open(camera1_rot_trans_filename, 'w')

    outf.write('R:\n')
    for l in R1:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')

    outf.write('T:\n')
    for l in T1:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')
    outf.close()

    return R0, T0, R1, T1

def load_saved_intrinsics(report_path):
    report = yaml.safe_load(report_path.read_text(encoding='utf-8'))
    resolution_keys = ('frame_width', 'frame_height')
    if any(report['settings'][key] != calibration_settings[key] for key in resolution_keys):
        raise ValueError('当前采集分辨率与内参报告中的分辨率不同。')
    cameras = []
    for name in ('camera0', 'camera1'):
        stats = dict(report[name])
        matrix = np.asarray(stats.pop('camera_matrix'), dtype=float)
        distortion = np.asarray(stats.pop('distort_coeffs'), dtype=float).reshape(1, -1)
        if (matrix.shape != (3, 3) or distortion.size not in (4, 5, 8, 12, 14) or
                not np.isfinite(matrix).all() or not np.isfinite(distortion).all()):
            raise ValueError(f'{name} 的内参报告格式有误：{report_path}')
        cameras.append((matrix, distortion, stats))
    return cameras


def main():
    parser = argparse.ArgumentParser(description='双摄黑点板标定')
    parser.add_argument('config', help='相机与黑点板配置 YAML')
    parser.add_argument('--offline', nargs='?', const='.', type=Path, metavar='照片目录',
                        help='用已有 frames 和 frames_pair 重算，无需打开相机')
    parser.add_argument('--reuse-intrinsics', type=Path, metavar='标定报告',
                        help='沿用指定 YAML 内参，只拍摄并计算双目外参')
    parser.add_argument('--activate', action='store_true', help='参数保存且通过基本质量检查后设为实时标定')
    args = parser.parse_args()
    parse_calibration_settings_file(args.config)
    calibration_pattern()

    runs = Path('calibration_runs')
    runs.mkdir(exist_ok=True)
    result_dir = Path(tempfile.mkdtemp(prefix='run_', dir=runs))
    (result_dir / 'calibration_settings.yaml').write_text(
        yaml.safe_dump(calibration_settings, sort_keys=False, allow_unicode=True), encoding='utf-8')
    source_dir = args.offline.resolve() if args.offline is not None else result_dir
    print(f'本轮输出目录：{result_dir}', flush=True)
    review = args.offline is None
    if args.reuse_intrinsics is not None:
        (left_matrix, left_dist, left_stats), (right_matrix, right_dist, right_stats) = (
            load_saved_intrinsics(args.reuse_intrinsics)
        )
        print(f'沿用内参：{args.reuse_intrinsics}', flush=True)
    else:
        if review:
            print('依次拍摄 camera0、camera1。按 S 保存，拍够后按 Q 结束当前相机。')
            save_frames_single_camera('camera0', source_dir / 'frames')
            save_frames_single_camera('camera1', source_dir / 'frames')
        left_matrix, left_dist, left_stats = calibrate_camera_for_intrinsic_parameters(
            str(source_dir / 'frames' / 'camera0_*.png'), review=review)
        right_matrix, right_dist, right_stats = calibrate_camera_for_intrinsic_parameters(
            str(source_dir / 'frames' / 'camera1_*.png'), review=review)
    if review:
        print('两台相机同时预览。板摆稳后按 S 保存一对，拍够后按 Q 开始标定。')
        save_frames_two_cams('camera0', 'camera1', source_dir / 'frames_pair')
    rotation, translation, stereo_stats = stereo_calibrate(
        left_matrix, left_dist, right_matrix, right_dist,
        str(source_dir / 'frames_pair' / 'camera0_*.png'),
        str(source_dir / 'frames_pair' / 'camera1_*.png'), review=review,
    )

    output_dir = result_dir / 'camera_parameters'
    save_camera_intrinsics(left_matrix, left_dist, 'camera0', output_dir)
    save_camera_intrinsics(right_matrix, right_dist, 'camera1', output_dir)
    identity, zero = np.eye(3), np.zeros((3, 1))
    save_extrinsic_calibration_parameters(identity, zero, rotation, translation, output_dir=output_dir)
    report = {
        'settings': calibration_settings,
        'acquisition_mode': 'live' if review else 'offline',
        'images_source': str(source_dir.resolve()),
        'validation_data': 'calibration_images',
        'camera0': {'camera_matrix': left_matrix.tolist(), 'distort_coeffs': left_dist.ravel().tolist(),
                    **left_stats},
        'camera1': {'camera_matrix': right_matrix.tolist(), 'distort_coeffs': right_dist.ravel().tolist(),
                    **right_stats},
        'stereo': {'rotation_camera0_to_camera1': rotation.tolist(),
                   'translation_camera0_to_camera1_cm': translation.ravel().tolist(),
                   **stereo_stats},
    }
    if args.reuse_intrinsics is not None:
        report['intrinsics_source'] = str(args.reuse_intrinsics)
    quality = calibration_quality(report)
    report['quality_check'] = quality
    report_path = output_dir / 'stereo_calibration.yaml'
    report_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print(f'计算已完成，参数和误差已保存到 {report_path}。基线还需要与实测镜头间距核对。')
    if not quality['passed']:
        print('本轮未通过基本质量检查，不启用、不进入实时预览；原始照片和结果均已保留。')
        for reason in quality['reasons']:
            print(f'  - {reason}')
        return
    if args.activate:
        activate_calibration(report, output_dir)
        print('已设为本机实时深度使用的标定参数。')
    if review:
        print('标定计算已结束，进入坐标轴预览。点击预览窗口后按 Esc 退出。', flush=True)
        check_calibration('camera0', (left_matrix, left_dist, identity, zero),
                          'camera1', (right_matrix, right_dist, rotation, translation), _zshift=60.)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('标定已停止。已保存的照片可用 --offline 重新计算。')
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, cv.error) as error:
        sys.exit(str(error))
