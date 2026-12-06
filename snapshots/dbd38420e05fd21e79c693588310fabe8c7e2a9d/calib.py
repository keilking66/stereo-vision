import cv2 as cv
import glob
import numpy as np
import sys
from scipy import linalg
import yaml
import os

# 保存从 calibration_settings.yaml 读取的标定配置。
calibration_settings = {}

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

    return camera


# 打开单台相机的预览并保存标定照片。
def save_frames_single_camera(camera_name):

    # 创建保存单相机照片的 frames 文件夹。
    if not os.path.exists('frames'):
        os.mkdir('frames')

    # 读取采集张数、预览比例和拍照间隔。
    number_to_save = calibration_settings['mono_calibration_frames']
    view_resize = calibration_settings['view_resize']
    cooldown_time = calibration_settings['cooldown']

    cap = open_camera(camera_name)
    
    cooldown = cooldown_time
    start = False
    saved_count = 0

    while True:
    
        ret, frame = cap.read()
        if ret == False:
            # 读不到相机画面时退出程序。
            print("No video data received from camera. Exiting...")
            quit()

        frame_small = cv.resize(frame, None, fx = 1/view_resize, fy=1/view_resize)

        if not start:
            cv.putText(frame_small, "Press SPACEBAR to start collection frames", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
        
        if start:
            cooldown -= 1
            cv.putText(frame_small, "Cooldown: " + str(cooldown), (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame_small, "Num frames: " + str(saved_count), (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            
            # 倒计数到零时保存当前帧。
            if cooldown <= 0:
                savename = os.path.join('frames', camera_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename, frame)
                saved_count += 1
                cooldown = cooldown_time

        cv.imshow('frame_small', frame_small)
        k = cv.waitKey(1)
        
        if k == 27:
            # 按 Esc 退出程序。
            quit()

        if k == 32:
            # 按空格开始自动采集。
            start = True

        # 保存到指定张数后结束采集。
        if saved_count == number_to_save: break

    cv.destroyAllWindows()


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


# 用保存的标定板照片标定单台相机，求出内参和畸变系数。
def calibrate_camera_for_intrinsic_parameters(images_prefix):
    
    # images_prefix 包含相机名称，例如 "frames/camera0*"。
    images_names = glob.glob(images_prefix)

    # 读取这一台相机的所有标定照片。
    images = [cv.imread(imname, 1) for imname in images_names]

    pattern_size, objp, circle_flags = calibration_pattern()

    # 从第一张图读取分辨率，这批照片的尺寸应一致。
    width = images[0].shape[1]
    height = images[0].shape[0]

    # 收集照片上的标定点坐标。
    imgpoints = [] # 二维图像坐标，单位为像素。

    # 收集与图像圆心一一对应的板坐标。
    objpoints = [] # 标定板坐标系中的三维点。


    for frame in images:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        ret, centers = cv.findCirclesGrid(gray, pattern_size, flags=circle_flags)

        if ret == True:

            draw_circle_centers(frame, centers)
            cv.putText(frame, 'If detected points are poor, press "s" to skip this sample', (25, 25), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)

            cv.imshow('img', frame)
            k = cv.waitKey(0)

            if k & 0xFF == ord('s'):
                print('skipping')
                continue

            objpoints.append(objp)
            imgpoints.append(centers)


    cv.destroyAllWindows()
    if not objpoints:
        raise ValueError(f'没有可用的单目标定照片，请检查板的配置和照片中的完整点阵：{images_prefix}')
    ret, cmtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, (width, height), None, None)
    print('rmse:', ret)
    print('camera matrix:\n', cmtx)
    print('distortion coeffs:', dist)

    return cmtx, dist

# 把相机内参和畸变系数保存到文件。
def save_camera_intrinsics(camera_matrix, distortion_coefs, camera_name):

    # 按需创建 camera_parameters 文件夹。
    if not os.path.exists('camera_parameters'):
        os.mkdir('camera_parameters')

    out_filename = os.path.join('camera_parameters', camera_name + '_intrinsics.dat')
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


# 打开两台相机的预览，成对保存标定照片。
def save_frames_two_cams(camera0_name, camera1_name):

    # 按需创建保存左右图对的 frames_pair 文件夹。
    if not os.path.exists('frames_pair'):
        os.mkdir('frames_pair')

    # 读取预览比例、自动拍照间隔和要保存的图对数量。
    view_resize = calibration_settings['view_resize']
    cooldown_time = calibration_settings['cooldown']    
    number_to_save = calibration_settings['stereo_calibration_frames']

    cap0 = open_camera(camera0_name)
    cap1 = open_camera(camera1_name)

    cooldown = cooldown_time
    start = False
    saved_count = 0
    while True:

        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        if not ret0 or not ret1:
            print('Cameras not returning video data. Exiting...')
            quit()

        frame0_small = cv.resize(frame0, None, fx=1./view_resize, fy=1./view_resize)
        frame1_small = cv.resize(frame1, None, fx=1./view_resize, fy=1./view_resize)

        if not start:
            cv.putText(frame0_small, "Make sure both cameras can see the calibration pattern well", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.putText(frame0_small, "Press SPACEBAR to start collection frames", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
        
        if start:
            cooldown -= 1
            cv.putText(frame0_small, "Cooldown: " + str(cooldown), (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame0_small, "Num frames: " + str(saved_count), (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            
            cv.putText(frame1_small, "Cooldown: " + str(cooldown), (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame1_small, "Num frames: " + str(saved_count), (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)

            # 倒计数到零时保存一对照片，左右文件共用一个编号。
            if cooldown <= 0:
                savename = os.path.join('frames_pair', camera0_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename, frame0)

                savename = os.path.join('frames_pair', camera1_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename, frame1)

                saved_count += 1
                cooldown = cooldown_time

        cv.imshow('frame0_small', frame0_small)
        cv.imshow('frame1_small', frame1_small)
        k = cv.waitKey(1)
        
        if k == 27:
            # 按 Esc 退出程序。
            quit()

        if k == 32:
            # 按空格开始自动采集。
            start = True

        # 保存到指定组数后结束采集。
        if saved_count == number_to_save: break

    cv.destroyAllWindows()


# 读取左右图对并做双目标定，求出相机 0 到相机 1 的坐标变换。
def stereo_calibrate(mtx0, dist0, mtx1, dist1, frames_prefix_c0, frames_prefix_c1):
    # 分别列出两路的照片文件，排序后按顺序配对。
    c0_images_names = sorted(glob.glob(frames_prefix_c0))
    c1_images_names = sorted(glob.glob(frames_prefix_c1))

    # 读取两路的照片。
    c0_images = [cv.imread(imname, 1) for imname in c0_images_names]
    c1_images = [cv.imread(imname, 1) for imname in c1_images_names]

    # 设置双目标定优化的停止条件。标定结果不理想时可检查这项设置。
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.001)

    pattern_size, objp, circle_flags = calibration_pattern()

    # 从第一张左图读取分辨率，两路标定图的尺寸应一致。
    width = c0_images[0].shape[1]
    height = c0_images[0].shape[0]

    # 分别收集左右照片上的标定点坐标，单位为像素。
    imgpoints_left = []
    imgpoints_right = []

    # 收集与左右图像圆心对应的板坐标。
    objpoints = [] # 标定板坐标系中的三维点。

    for frame0, frame1 in zip(c0_images, c1_images):
        gray1 = cv.cvtColor(frame0, cv.COLOR_BGR2GRAY)
        gray2 = cv.cvtColor(frame1, cv.COLOR_BGR2GRAY)
        c_ret1, centers1 = cv.findCirclesGrid(gray1, pattern_size, flags=circle_flags)
        c_ret2, centers2 = cv.findCirclesGrid(gray2, pattern_size, flags=circle_flags)

        if c_ret1 == True and c_ret2 == True:

            p0_c1 = centers1[0, 0].astype(np.int32)
            p0_c2 = centers2[0, 0].astype(np.int32)

            draw_circle_centers(frame0, centers1)
            cv.putText(frame0, 'O', (p0_c1[0], p0_c1[1]), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.imshow('img', frame0)

            draw_circle_centers(frame1, centers2)
            cv.putText(frame1, 'O', (p0_c2[0], p0_c2[1]), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.imshow('img2', frame1)
            k = cv.waitKey(0)

            if k & 0xFF == ord('s'):
                print('skipping')
                continue

            objpoints.append(objp)
            imgpoints_left.append(centers1)
            imgpoints_right.append(centers2)

    if not objpoints:
        cv.destroyAllWindows()
        raise ValueError('没有可用的双目标定图对，请确认同一对照片都能识别完整点阵。')

    stereocalibration_flags = cv.CALIB_FIX_INTRINSIC
    ret, CM1, dist0, CM2, dist1, R, T, E, F = cv.stereoCalibrate(objpoints, imgpoints_left, imgpoints_right, mtx0, dist0,
                                                                 mtx1, dist1, (width, height), criteria = criteria, flags = stereocalibration_flags)

    print('rmse: ', ret)
    cv.destroyAllWindows()
    return R, T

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

    cap0 = open_camera(camera0_name)
    cap1 = open_camera(camera1_name)

    while True:

        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        if not ret0 or not ret1:
            print('Video stream not returning frame data')
            quit()

        # 用红、绿、蓝依次表示 X、Y、Z 轴，颜色元组按 OpenCV 的 BGR 顺序写。
        colors = [(0,0,255), (0,255,0), (255,0,0)]
        # 在相机 0 的画面上画出投影后的坐标轴。
        origin = tuple(pixel_points_camera0[0].astype(np.int32))
        for col, _p in zip(colors, pixel_points_camera0[1:]):
            _p = tuple(_p.astype(np.int32))
            cv.line(frame0, origin, _p, col, 2)
        
        # 在相机 1 的画面上画出投影后的坐标轴。
        origin = tuple(pixel_points_camera1[0].astype(np.int32))
        for col, _p in zip(colors, pixel_points_camera1[1:]):
            _p = tuple(_p.astype(np.int32))
            cv.line(frame1, origin, _p, col, 2)

        cv.imshow('frame0', frame0)
        cv.imshow('frame1', frame1)

        k = cv.waitKey(1)
        if k == 27: break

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


def save_extrinsic_calibration_parameters(R0, T0, R1, T1, prefix = ''):
    
    # 按需创建 camera_parameters 文件夹。
    if not os.path.exists('camera_parameters'):
        os.mkdir('camera_parameters')

    camera0_rot_trans_filename = os.path.join('camera_parameters', prefix + 'camera0_rot_trans.dat')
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
    camera1_rot_trans_filename = os.path.join('camera_parameters', prefix + 'camera1_rot_trans.dat')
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

if __name__ == '__main__':

    if len(sys.argv) != 2:
        print('Call with settings filename: "python3 calibrate.py calibration_settings.yaml"')
        quit()
    
    # 读取相机标定配置。
    parse_calibration_settings_file(sys.argv[1])
    try:
        calibration_pattern()
    except ValueError as error:
        sys.exit(str(error))


    """第 1 步：分别拍摄两台相机的单目标定照片"""
    save_frames_single_camera('camera0') # 保存相机 0 的单目标定照片。
    save_frames_single_camera('camera1') # 保存相机 1 的单目标定照片。


    """第 2 步：计算并保存两台相机各自的内参"""
    # 计算相机 0 的内参和畸变系数。
    images_prefix = os.path.join('frames', 'camera0*')
    cmtx0, dist0 = calibrate_camera_for_intrinsic_parameters(images_prefix) 
    save_camera_intrinsics(cmtx0, dist0, 'camera0') # 把相机 0 的内参矩阵和畸变系数写入文件。
    # 计算相机 1 的内参和畸变系数。
    images_prefix = os.path.join('frames', 'camera1*')
    cmtx1, dist1 = calibrate_camera_for_intrinsic_parameters(images_prefix)
    save_camera_intrinsics(cmtx1, dist1, 'camera1') # 把相机 1 的内参矩阵和畸变系数写入文件。


    """第 3 步：拍摄并保存左右标定图对"""
    save_frames_two_cams('camera0', 'camera1') # 成对保存两台相机的标定照片。


    """第 4 步：用左右标定图对求出相机 0 到相机 1 的旋转和平移"""
    frames_prefix_c0 = os.path.join('frames_pair', 'camera0*')
    frames_prefix_c1 = os.path.join('frames_pair', 'camera1*')
    R, T = stereo_calibrate(cmtx0, dist0, cmtx1, dist1, frames_prefix_c0, frames_prefix_c1)


    """第 5 步：以相机 0 的坐标系作为世界坐标系，保存外参"""
    # 世界坐标系与相机 0 坐标系重合，因此旋转为单位矩阵，平移为零向量。
    R0 = np.eye(3, dtype=np.float32)
    T0 = np.array([0., 0., 0.]).reshape((3, 1))

    save_extrinsic_calibration_parameters(R0, T0, R, T) # 把两台相机的旋转和平移写入文件。
    R1 = R; T1 = T # 用 R1 和 T1 表示相机 1 的旋转和平移。
    # 在左右画面上查看投影坐标轴，目视检查标定结果。
    camera0_data = [cmtx0, dist0, R0, T0]
    camera1_data = [cmtx1, dist1, R1, T1]
    check_calibration('camera0', camera0_data, 'camera1', camera1_data, _zshift = 60.)


    """可选：另选世界坐标系原点，再保存外参"""
    # 求从自定义世界坐标系到相机 0 的旋转和平移。
    # R_W0, T_W0 = get_world_space_origin(cmtx0, dist0, os.path.join('frames_pair', 'camera0_4.png'))
    # 求从自定义世界坐标系到相机 1 的旋转和平移。
    # R_W1, T_W1 = get_cam1_to_world_transforms(cmtx0, dist0, R_W0, T_W0,
    #                                           cmtx1, dist1, R1, T1,
    #                                           os.path.join('frames_pair', 'camera0_4.png'),
    #                                           os.path.join('frames_pair', 'camera1_4.png'),)

    # 把以自定义世界坐标系为参考的外参写入文件。
    # save_extrinsic_calibration_parameters(R_W0, T_W0, R_W1, T_W1, prefix = 'world_to_') # 把旋转和平移写入文件。

