"""生成“双目标定 → ERP 矫正 → 视差推理 → 深度”的网页演示。

在项目根目录执行：
  ~/.cache/stereo-raft/venv/bin/python demo/build_demo.py

读取一轮标定结果和其中的照片对，实际跑一遍 ERP 矫正和 RAFT-Stereo，
把图片、视差和参数写进单个 HTML 文件。网页里的深度由浏览器按同一公式现算。
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import depth as pinhole  # noqa: E402  项目原有的读参与针孔矫正流程
import erp_pipeline as erp  # noqa: E402

DISPARITY_SCALE = 64  # 视差乘以该值后存成 16 位整数


def data_uri(image, extension, mime, options=()):
    ok, buffer = cv.imencode(extension, image, list(options))
    if not ok:
        raise OSError('图片编码失败')
    return f'data:{mime};base64,' + base64.b64encode(buffer.tobytes()).decode('ascii')


def jpeg_uri(image, width):
    height = round(image.shape[0] * width / image.shape[1])
    small = cv.resize(image, (width, height), interpolation=cv.INTER_AREA)
    return data_uri(small, '.jpg', 'image/jpeg', (cv.IMWRITE_JPEG_QUALITY, 80))


def disparity_png_uri(disparity, valid, inside):
    """R、G 通道存视差绝对值（高、低字节），B 通道存状态：255 有效，128 未通过一致性检查，0 在画面外。"""
    code = np.clip(np.rint(np.abs(disparity) * DISPARITY_SCALE), 0, 65535).astype(np.uint16)
    status = np.where(valid, 255, np.where(inside, 128, 0)).astype(np.uint8)
    code[status == 0] = 0
    bgr = np.dstack([status, (code & 255).astype(np.uint8), (code >> 8).astype(np.uint8)])
    return data_uri(bgr, '.png', 'image/png', (cv.IMWRITE_PNG_COMPRESSION, 9))


def bilinear(values, valid, x, y):
    """在有效像素上做双线性取样。四个邻点有任何一个无效就返回 NaN。"""
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    height, width = values.shape
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < width - 1) & (y0 < height - 1)
    x0c, y0c = np.clip(x0, 0, width - 2), np.clip(y0, 0, height - 2)
    fx, fy = x - x0c, y - y0c
    result = np.zeros(len(x))
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            ok &= valid[y0c + dy, x0c + dx]
            result += values[y0c + dy, x0c + dx] * wx * wy
    result[~ok] = np.nan
    return result


class Rig:
    def __init__(self, params, size):
        self.size = size
        self.cameras = [pinhole.read_parameters(params / f'camera{i}_intrinsics.dat', 'intrinsic:', 'distortion:')
                        for i in range(2)]
        (r0, t0), (r1, t1) = [pinhole.read_parameters(params / f'camera{i}_rot_trans.dat', 'R:', 'T:')
                              for i in range(2)]
        self.rotation = r1 @ r0.T
        self.translation = t1 - self.rotation @ t0
        (k0, d0), (k1, d1) = self.cameras
        rr0, rr1, p0, p1, _, _, _ = cv.stereoRectify(
            k0, d0, k1, d1, size, self.rotation, self.translation.reshape(3, 1),
            flags=cv.CALIB_ZERO_DISPARITY, alpha=-1,
        )
        self.rectify = (rr0, rr1)
        self.pinhole_projection = (p0, p1)
        # 相机 1 的光心在相机 0 矫正坐标系里的位置，理论上只有 x 分量。
        center = rr0 @ (-self.rotation.T @ self.translation)
        if np.abs(center[1:]).max() > 1e-6 * abs(center[0]):
            raise ValueError('矫正坐标系的 x 轴没有对准基线。')
        self.camera1_x = float(center[0])
        self.grid = erp.choose_grid(size, p0[0, 0], self.rectify)
        self.maps = [erp.erp_maps(self.grid, k, d, rr, size) for (k, d), rr in zip(self.cameras, self.rectify)]

    def rectify_images(self, images):
        return [cv.remap(image, map_x, map_y, cv.INTER_LINEAR) for image, (map_x, map_y, _) in zip(images, self.maps)]

    def dots_to_erp(self, dots):
        return [erp.image_points_to_erp(points, self.grid, k, d, rr)
                for points, (k, d), rr in zip(dots, self.cameras, self.rectify)]


def find_dots(image, pattern_size):
    found, centers = cv.findCirclesGrid(cv.cvtColor(image, cv.COLOR_BGR2GRAY), pattern_size,
                                        flags=cv.CALIB_CB_SYMMETRIC_GRID)
    return centers.reshape(-1, 2).astype(np.float64) if found else None


def geometric_points(rig, erp_dots):
    """只用两张图里的圆心坐标和 ERP 公式三角化，不经过匹配模型。"""
    disparity = erp_dots[0][:, 0] - erp_dots[1][:, 0]
    beta0, alpha = rig.grid.angles(erp_dots[0][:, 0], erp_dots[0][:, 1])
    delta = -disparity * rig.grid.step
    distance = -rig.camera1_x * np.cos(beta0 + delta) / np.sin(delta)
    return erp.rays_from_angles(beta0, alpha) * distance[:, None]


def process_pair(rig, raft, run, index, pattern_size, match_width):
    images = [cv.imread(str(run / 'frames_pair' / f'camera{c}_{index}.png')) for c in range(2)]
    if any(image is None or image.shape[1::-1] != rig.size for image in images):
        raise ValueError(f'第 {index} 对照片无法读取或分辨率不符。')
    rectified = rig.rectify_images(images)
    grid = rig.grid.resized(match_width)
    small_size = (grid.width, grid.height)
    small = [cv.resize(image, small_size, interpolation=cv.INTER_AREA) for image in rectified]
    masks = [cv.resize(inside.astype(np.uint8), small_size, interpolation=cv.INTER_NEAREST) != 0
             for _, _, inside in rig.maps]
    disparity, valid = raft(small, masks, 0, int(np.sign(rig.camera1_x)))
    points, distance = erp.disparity_to_points(disparity.astype(np.float64), grid, rig.camera1_x)
    valid = valid & np.isfinite(distance) & (distance > 0)

    result = {
        'images': images, 'rectified': rectified, 'disparity': disparity, 'valid': valid, 'inside': masks[0],
        'grid': grid, 'valid_ratio': float(valid.mean()),
        'median_depth_m': float(np.median(points[..., 2][valid]) / 100) if valid.any() else None,
        'dots': None,
    }
    dots = [find_dots(image, pattern_size) for image in images]
    if all(points is not None for points in dots):
        erp_dots = rig.dots_to_erp(dots)
        reference = geometric_points(rig, erp_dots)
        # 在匹配分辨率的视差图上取圆心处的视差，再按同一公式换算。
        scale = grid.width / rig.grid.width
        u_small = (erp_dots[0][:, 0] + 0.5) * scale - 0.5
        v_small = (erp_dots[0][:, 1] + 0.5) * grid.height / rig.grid.height - 0.5
        sampled = bilinear(disparity.astype(np.float64), valid, u_small, v_small)
        beta0, alpha = rig.grid.angles(erp_dots[0][:, 0], erp_dots[0][:, 1])
        delta = -sampled * grid.step
        model = erp.rays_from_angles(beta0, alpha) * (-rig.camera1_x * np.cos(beta0 + delta) / np.sin(delta))[:, None]
        result['dots'] = {
            'raw': dots, 'erp': erp_dots, 'reference': reference, 'model': model,
            'row_error': np.abs(erp_dots[0][:, 1] - erp_dots[1][:, 1]),
        }
    return result


def neighbour_spacings(points, pattern_size):
    """相邻圆心之间的三维距离。标定板上这个距离是已知的。"""
    columns, rows = pattern_size
    board = points.reshape(rows, columns, 3)
    horizontal = np.linalg.norm(board[:, 1:] - board[:, :-1], axis=2).ravel()
    vertical = np.linalg.norm(board[1:] - board[:-1], axis=2).ravel()
    return np.concatenate([horizontal, vertical])


def rounded(array, digits):
    return np.round(np.asarray(array, dtype=np.float64), digits).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=Path('calibration_runs/run_qv_duiw4'), help='标定轮次目录')
    parser.add_argument('--config', type=Path, default=Path('calibration_settings.yaml'))
    parser.add_argument('--pairs', type=int, nargs='+', default=[0, 7, 13, 19], help='放进网页的照片对编号')
    parser.add_argument('--raft-dir', type=Path, default=Path.home() / '.cache/stereo-raft')
    parser.add_argument('--raft-width', type=int, default=480, help='匹配宽度，与实时预览一致')
    parser.add_argument('--image-width', type=int, default=800, help='网页内嵌图片的宽度')
    parser.add_argument('--template', type=Path, default=HERE / 'template.html')
    parser.add_argument('--output', type=Path, default=HERE / 'stereo_erp_demo.html', help='可直接用浏览器打开的网页')
    parser.add_argument('--fragment', type=Path, help='另存一份不带 html/head 外壳的页面片段')
    parser.add_argument('--stats-only', action='store_true', help='只打印统计，不生成网页')
    args = parser.parse_args()

    settings = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    size = (settings['frame_width'], settings['frame_height'])
    pattern_size = (settings['circle_grid_columns'], settings['circle_grid_rows'])
    spacing = (settings['circle_grid_column_spacing_cm'], settings['circle_grid_row_spacing_cm'])
    if spacing[0] != spacing[1]:
        raise ValueError('演示里的点距检查假定横向与纵向点距相同。')
    params = args.run / 'camera_parameters'
    report = yaml.safe_load((params / 'stereo_calibration.yaml').read_text(encoding='utf-8'))
    rig = Rig(params, size)

    from raft_matcher import RaftMatcher
    raft = RaftMatcher(args.raft_dir.resolve())

    indices = sorted(int(path.stem.split('_')[1]) for path in (args.run / 'frames_pair').glob('camera0_*.png'))
    raft([np.zeros((270, 480, 3), np.uint8)] * 2, [np.ones((270, 480), bool)] * 2, 0, -1)  # 预热
    results = {index: process_pair(rig, raft, args.run, index, pattern_size, args.raft_width) for index in indices}

    # 所有照片对的统计。这些照片也参与了标定拟合，只能说明流程内部自洽。
    with_dots = {index: result for index, result in results.items() if result['dots']}
    row_error = np.concatenate([result['dots']['row_error'] for result in with_dots.values()])
    reference_range = np.concatenate([np.linalg.norm(r['dots']['reference'], axis=1) for r in with_dots.values()])
    model_range = np.concatenate([np.linalg.norm(r['dots']['model'], axis=1) for r in with_dots.values()])
    sampled = np.isfinite(model_range)
    relative = np.abs(model_range[sampled] - reference_range[sampled]) / reference_range[sampled]
    geometric_spacing = np.concatenate([neighbour_spacings(r['dots']['reference'], pattern_size)
                                        for r in with_dots.values()])
    model_spacing = np.concatenate([neighbour_spacings(r['dots']['model'], pattern_size) for r in with_dots.values()])
    model_spacing = model_spacing[np.isfinite(model_spacing)]
    checks = {
        'pairs': len(with_dots), 'dots': int(len(row_error)),
        'row_error_median_px': float(np.median(row_error)), 'row_error_p95_px': float(np.percentile(row_error, 95)),
        'dots_with_depth': int(sampled.sum()),
        'range_error_median_pct': float(np.median(relative) * 100),
        'range_error_p95_pct': float(np.percentile(relative, 95) * 100),
        'board_range_cm': [float(reference_range.min()), float(reference_range.max())],
        'spacing_cm': float(spacing[0]),
        'geometric_spacing_median_cm': float(np.median(geometric_spacing)),
        'geometric_spacing_p5_p95_cm': np.percentile(geometric_spacing, [5, 95]).tolist(),
        'model_spacing_median_cm': float(np.median(model_spacing)),
        'model_spacing_p5_p95_cm': np.percentile(model_spacing, [5, 95]).tolist(),
        'valid_ratio_mean': float(np.mean([r['valid_ratio'] for r in results.values()])),
        'valid_ratio_range': [float(min(r['valid_ratio'] for r in results.values())),
                              float(max(r['valid_ratio'] for r in results.values()))],
    }
    print(json.dumps(checks, ensure_ascii=False, indent=1))
    for index in args.pairs:
        result = results[index]
        print(f'第 {index} 对：有效 {result["valid_ratio"]:.1%}，深度中位数 {result["median_depth_m"]:.2f} m')
    if args.stats_only:
        return

    (k0, d0), (k1, d1) = rig.cameras
    grid = rig.grid
    small_grid = results[args.pairs[0]]['grid']
    boards = []
    for index, result in with_dots.items():
        board = result['dots']['reference'].reshape(pattern_size[1], pattern_size[0], 3)
        middle = pattern_size[1] // 2
        boards.append({'pair': index, 'left': rounded(board[middle, 0], 2), 'right': rounded(board[middle, -1], 2),
                       'range_cm': round(float(np.linalg.norm(board.reshape(-1, 3).mean(axis=0))), 1)})

    def grid_dict(g):
        return {'width': g.width, 'height': g.height, 'step': g.step, 'cu': g.cu, 'cv': g.cv,
                'beta_c': g.beta_c, 'alpha_c': g.alpha_c}

    def camera_report(name):
        entry = report[name]
        return {'rms_px': entry['rms_px'], 'accepted': entry['accepted_images'], 'total': entry['total_images'],
                'per_image': [[name, round(value, 4)] for name, value in entry['per_image_mean_px'].items()]}

    # 原图左右边缘中点的视线方向，用来说明镜头实际的横向视野。
    edges = np.array([[0, (size[1] - 1) / 2], [size[0] - 1, (size[1] - 1) / 2]])
    raw_hfov = []
    for (k, d), rr in zip(rig.cameras, rig.rectify):
        normalized = cv.undistortPoints(edges.reshape(-1, 1, 2), k, d).reshape(-1, 2)
        beta, _ = erp.angles_from_rays(np.c_[normalized, np.ones(2)] @ rr.T)
        raw_hfov.append(float(np.degrees(beta[1] - beta[0])))

    data = {
        'run': args.run.name,
        'raw_hfov_deg': float(np.mean(raw_hfov)),
        'image_size': list(size),
        'pattern': {'columns': pattern_size[0], 'rows': pattern_size[1], 'spacing_cm': spacing[0]},
        'cameras': [
            {'K': k.tolist(), 'dist': d.tolist(), 'rectify': rr.tolist(),
             'r_limit': erp.monotonic_radius_limit(d), **camera_report(f'camera{i}')}
            for i, ((k, d), rr) in enumerate(zip(rig.cameras, rig.rectify))
        ],
        'stereo': {
            'rotation': rig.rotation.tolist(), 'translation_cm': rig.translation.tolist(),
            'baseline_cm': float(np.linalg.norm(rig.translation)), 'camera1_x_cm': rig.camera1_x,
            'rms_px': report['stereo']['rms_px'], 'accepted_pairs': report['stereo']['accepted_pairs'],
            'pinhole_row_error_median_px': report['stereo']['rectified_alignment_median_px'],
            'pinhole_row_error_p95_px': report['stereo']['rectified_alignment_p95_px'],
        },
        'grid': grid_dict(grid),
        'match_grid': grid_dict(small_grid),
        'erp_coverage': [float(inside.mean()) for _, _, inside in rig.maps],
        'disparity_scale': DISPARITY_SCALE,
        'checks': checks,
        'boards': boards,
        'pairs': [],
    }
    for index in args.pairs:
        result = results[index]
        entry = {
            'id': index, 'valid_ratio': result['valid_ratio'], 'median_depth_m': result['median_depth_m'],
            'raw': [jpeg_uri(image, args.image_width) for image in result['images']],
            'erp': [jpeg_uri(image, args.image_width) for image in result['rectified']],
            'disparity': disparity_png_uri(result['disparity'], result['valid'], result['inside']),
        }
        if result['dots']:
            entry['dots_raw'] = [rounded(points, 1) for points in result['dots']['raw']]
            entry['dots_erp'] = [rounded(points, 1) for points in result['dots']['erp']]
            entry['row_error_median_px'] = float(np.median(result['dots']['row_error']))
        data['pairs'].append(entry)

    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    template = args.template.read_text(encoding='utf-8')
    if template.count('__DEMO_DATA__') != 1:
        raise ValueError('模板里应当恰好有一个 __DEMO_DATA__ 占位符。')
    fragment = template.replace('__DEMO_DATA__', payload)
    shell = ('<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
             '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
             '</head>\n<body>\n{}\n</body>\n</html>\n')
    args.output.write_text(shell.format(fragment), encoding='utf-8')
    print(f'已生成 {args.output}（{args.output.stat().st_size / 1e6:.2f} MB）')
    if args.fragment:
        args.fragment.write_text(fragment, encoding='utf-8')
        print(f'已生成页面片段 {args.fragment}')


if __name__ == '__main__':
    main()
