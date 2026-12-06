"""查看 depth.py 输出目录中的彩色点云，也可保存三维预览 PNG。"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='含 points_m.npy 和 rectified_left.png 的目录')
    parser.add_argument('--max-depth', type=float, default=5, help='显示的最大前向深度，默认 5 米')
    parser.add_argument('--max-points', type=int, default=20000, help='显示点数上限，原始文件保持完整')
    parser.add_argument('--save', type=Path, help='保存预览 PNG，不打开窗口')
    args = parser.parse_args()
    if not np.isfinite(args.max_depth) or args.max_depth <= 0 or args.max_points < 1:
        parser.error('深度和点数上限必须为正数。')
    points = np.load(args.output / 'points_m.npy', allow_pickle=False)
    color = cv.imread(str(args.output / 'rectified_left.png'))
    if points.ndim != 3 or points.shape[2] != 3 or color is None or color.shape != points.shape:
        raise ValueError('XYZ 与左图不存在或尺寸不一致。')
    selected = np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0) & (points[:, :, 2] <= args.max_depth)
    xyz, rgb = points[selected], color[selected][:, ::-1] / 255
    if not len(xyz):
        raise ValueError('当前深度范围内没有有效点。请检查结果或增大 --max-depth。')
    indices = np.linspace(0, len(xyz) - 1, min(len(xyz), args.max_points), dtype=int)
    xyz, rgb = xyz[indices], rgb[indices]
    import matplotlib
    if args.save:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')
    # 显示时将光轴放在图的纵深方向，向下的相机 Y 翻为屏幕向上。
    ax.scatter(xyz[:, 0], xyz[:, 2], -xyz[:, 1], c=rgb, s=1, depthshade=False)
    ax.set(xlabel='X right (m)', ylabel='Z forward (m)', zlabel='-Y up (m)',
           title=f'Rectified camera 0 | {len(xyz):,} displayed points | Z <= {args.max_depth:g} m')
    span = np.ptp(xyz, axis=0)
    ax.set_box_aspect(np.maximum(span[[0, 2, 1]], 0.01))
    ax.view_init(elev=15, azim=-75)
    fig.tight_layout()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=150)
        print(f'点云预览：{args.save}')
    else:
        print('拖动旋转点云；关闭窗口退出。XYZ 文件单位为米，Y 向下，Z 向前。')
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
