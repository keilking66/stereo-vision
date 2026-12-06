"""ERP（等距柱状投影）双目矫正，以及角度视差转深度。

约定：矫正坐标系沿用 OpenCV stereoRectify 给出的旋转，x 轴沿基线、z 轴朝前。
ERP 图的列对应 β（射线偏离“垂直基线平面”的角度），行对应 α（极平面绕基线转过的角度）。
同一个空间点在两台相机里的 α 相同，所以对应点落在同一行。
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class ErpGrid:
    """一张 ERP 图的像素与角度换算关系。角度单位为弧度。"""
    width: int
    height: int
    step: float      # 每个像素对应的角度
    cu: float        # β = beta_c 所在的列
    cv: float        # α = alpha_c 所在的行
    beta_c: float
    alpha_c: float
    step_y: float | None = None  # 缩放高度取整时，纵向角度步长可能与横向不同。

    @property
    def vertical_step(self):
        return self.step if self.step_y is None else self.step_y

    def angles(self, u, v):
        return (u - self.cu) * self.step + self.beta_c, (v - self.cv) * self.vertical_step + self.alpha_c

    def pixels(self, beta, alpha):
        return (beta - self.beta_c) / self.step + self.cu, (alpha - self.alpha_c) / self.vertical_step + self.cv

    def resized(self, width):
        """按像素中心对齐的方式缩放，与 cv.resize 的取样位置一致。"""
        scale = width / self.width
        height = max(1, round(self.height * scale))
        return ErpGrid(width, height, self.step / scale,
                       (self.cu + 0.5) * scale - 0.5, (self.cv + 0.5) * height / self.height - 0.5,
                       self.beta_c, self.alpha_c, self.vertical_step * self.height / height)


@dataclass
class ErpReprojection:
    """匹配图的角度网格与有符号基线；与针孔 Q 重投影明确区分。"""
    grid: ErpGrid
    camera1_x_cm: float


def rays_from_angles(beta, alpha):
    cos_beta = np.cos(beta)
    return np.stack([np.sin(beta), cos_beta * np.sin(alpha), cos_beta * np.cos(alpha)], axis=-1)


def angles_from_rays(rays):
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
    return np.arctan2(x, np.hypot(y, z)), np.arctan2(y, z)


def monotonic_radius_limit(distortion):
    """径向畸变多项式只在一定半径内单调。超出后会把视野外的射线折回图内。"""
    k1, k2, _, _, k3 = distortion[:5]
    radius = np.linspace(0, 4, 40001)
    distorted = radius * (1 + k1 * radius**2 + k2 * radius**4 + k3 * radius**6)
    falling = np.nonzero(np.diff(distorted) <= 0)[0]
    return float(radius[falling[0]]) if len(falling) else float('inf')


def project_rays(rays_camera, matrix, distortion):
    """把相机坐标系里的射线投到原始图像像素，返回坐标和是否在模型可用范围内。"""
    k1, k2, p1, p2, k3 = distortion[:5]
    z = rays_camera[..., 2]
    front = z > 1e-6
    safe_z = np.where(front, z, 1)
    x, y = rays_camera[..., 0] / safe_z, rays_camera[..., 1] / safe_z
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    pixel_x = matrix[0, 0] * xd + matrix[0, 2]
    pixel_y = matrix[1, 1] * yd + matrix[1, 2]
    usable = front & (r2 < monotonic_radius_limit(distortion)**2)
    return pixel_x, pixel_y, usable


def erp_maps(grid, matrix, distortion, rectify_rotation, image_size):
    """生成 cv.remap 用的取样图：ERP 像素 → 原图像素。"""
    u, v = np.meshgrid(np.arange(grid.width, dtype=np.float64), np.arange(grid.height, dtype=np.float64))
    rays = rays_from_angles(*grid.angles(u, v))
    # 矫正坐标 = R_rect · 相机坐标，所以反过来乘转置。行向量右乘 R_rect 即可。
    pixel_x, pixel_y, usable = project_rays(rays @ rectify_rotation, matrix, distortion)
    width, height = image_size
    inside = usable & (pixel_x >= 0) & (pixel_x < width - 1) & (pixel_y >= 0) & (pixel_y < height - 1)
    # 无效射线必须显示为黑色，也不能参与匹配。
    return (np.where(inside, pixel_x, -1).astype(np.float32),
            np.where(inside, pixel_y, -1).astype(np.float32), inside)


def image_points_to_erp(points, grid, matrix, distortion, rectify_rotation):
    """把原图上的像素点（例如标定板圆心）换算到 ERP 图的像素坐标。"""
    normalized = cv.undistortPoints(np.asarray(points, np.float64).reshape(-1, 1, 2), matrix, distortion)
    rays = np.concatenate([normalized.reshape(-1, 2), np.ones((len(normalized), 1))], axis=1)
    beta, alpha = angles_from_rays(rays @ rectify_rotation.T)
    return np.stack(grid.pixels(beta, alpha), axis=1)


def choose_grid(image_size, focal, rotations):
    """ERP 图与原图同尺寸，中心角分辨率与原图一致，视野中心取两台相机光轴的平均方向。"""
    axes = np.stack([rotation[:, 2] for rotation in rotations])
    beta, alpha = angles_from_rays(axes)
    width, height = image_size
    return ErpGrid(width, height, 1 / focal, (width - 1) / 2, (height - 1) / 2,
                   float(beta.mean()), float(alpha.mean()))


def disparity_to_points(disparity, grid, camera1_x):
    """角度视差转三维点。disparity 为相机 0 的列号减相机 1 的列号，camera1_x 为相机 1 在矫正坐标系的 x。

    返回矫正坐标系下的 XYZ（与 camera1_x 同单位）和到相机 0 的直线距离。
    """
    v, u = np.indices(disparity.shape, dtype=np.float64)
    beta0, alpha = grid.angles(u, v)
    delta = -disparity * grid.step          # β1 - β0，即两条射线在极平面里的夹角
    beta1 = beta0 + delta
    with np.errstate(divide='ignore', invalid='ignore'):
        distance = -camera1_x * np.cos(beta1) / np.sin(delta)   # 正弦定理
        points = rays_from_angles(beta0, alpha) * distance[..., None]
    return points, distance
