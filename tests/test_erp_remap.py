"""验证 ERP 逆映射、remap、缩放角度和米制三角化。"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth
from demo import erp_pipeline as erp


def test_inverse_map_matches_opencv_projection_and_remap():
    grid = erp.ErpGrid(64, 40, .01, 31.5, 19.5, .03, -.02)
    k = np.array([[80., 0, 63.5], [0, 82., 47.5], [0, 0, 1]])
    distortion = np.array([-.12, .03, .001, -.002, -.001])
    rotation, _ = cv.Rodrigues(np.array([.05, -.08, .02]))
    mx, my, valid = erp.erp_maps(grid, k, distortion, rotation, (128, 96))
    row, col = np.indices((grid.height, grid.width))
    beta, alpha = grid.angles(col, row)
    rays = np.stack((np.sin(beta), np.cos(beta) * np.sin(alpha), np.cos(beta) * np.cos(alpha)), axis=-1)
    expected, _ = cv.projectPoints((rays @ rotation).reshape(-1, 3), np.zeros(3), np.zeros(3), k, distortion)
    expected = expected.reshape(grid.height, grid.width, 2)
    np.testing.assert_allclose(mx[valid], expected[:, :, 0][valid], atol=1e-5)
    np.testing.assert_allclose(my[valid], expected[:, :, 1][valid], atol=1e-5)
    source_y, source_x = np.indices((96, 128), dtype=np.float32)
    remapped, = depth.apply_rectification([source_x + 2 * source_y], [(mx, my)])
    # OpenCV INTER_LINEAR 的插值表按 1/32 像素量化。
    np.testing.assert_allclose(remapped[valid], (mx + 2 * my)[valid], atol=.05)


def test_invalid_erp_rays_are_black():
    grid = erp.ErpGrid(64, 40, .08, 31.5, 19.5, 0, 0)
    k = np.array([[80., 0, 63.5], [0, 80., 47.5], [0, 0, 1]])
    mx, my, valid = erp.erp_maps(grid, k, np.zeros(5), np.eye(3), (128, 96))
    remapped, = depth.apply_rectification([np.full((96, 128, 3), 255, np.uint8)], [(mx, my)])
    assert valid.any() and (~valid).any()
    assert (remapped[~valid] == 0).all()
    assert (remapped[valid] == 255).all()


@pytest.mark.parametrize('width', [96, 48])
@pytest.mark.parametrize('camera1_x_cm', [-8., 8.])
def test_erp_triangulates_known_plane_in_meters(width, camera1_x_cm):
    native = erp.ErpGrid(96, 55, .009, 47.5, 27, .02, -.03)
    images = [np.zeros((55, 96, 3), np.uint8) for _ in range(2)]
    masks = [np.ones((55, 96), bool) for _ in range(2)]
    images, _, geometry = depth.resize_for_matching(
        images, masks, erp.ErpReprojection(native, camera1_x_cm), 0, width)
    grid = geometry.grid
    row, col = np.indices(images[0].shape[:2])
    beta, alpha = grid.angles(col, row)
    # 与原分辨率的像素中心反算独立比较，覆盖高度取整造成的非等比例缩放。
    beta_native, alpha_native = native.angles(
        (col + .5) * native.width / grid.width - .5,
        (row + .5) * native.height / grid.height - .5)
    np.testing.assert_allclose(beta, beta_native, atol=1e-14)
    np.testing.assert_allclose(alpha, alpha_native, atol=1e-14)
    z_cm = np.full_like(beta, 160.)
    y_cm = np.tan(alpha) * z_cm
    x_cm = np.tan(beta) * np.hypot(y_cm, z_cm)
    beta_other = np.arctan2(x_cm - camera1_x_cm, np.hypot(y_cm, z_cm))
    disparity = (beta - beta_other) / grid.step
    valid = np.ones(disparity.shape, bool)
    valid[0, 0] = False
    xyz = depth.disparity_to_points(disparity, valid, geometry)
    expected = np.stack((x_cm, y_cm, z_cm), axis=-1) / 100
    np.testing.assert_allclose(xyz[valid], expected[valid], atol=2e-7)
    assert np.isnan(xyz[0, 0]).all()


def test_erp_rejects_wrong_disparity_sign_and_zero():
    geometry = erp.ErpReprojection(erp.ErpGrid(4, 1, .01, 1.5, 0, 0, 0), 8.)
    disparity = np.array([[5., -5., 0., np.nan]])
    valid = np.ones((1, 4), bool)
    points = depth.disparity_to_points(disparity, valid, geometry)
    np.testing.assert_array_equal(valid, [[True, False, False, False]])
    assert np.isnan(points[~valid]).all()
