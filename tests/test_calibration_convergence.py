"""回归数据：run_jgghx90i 的 camera0 33 张图提取的圆心，不包含图像。

该数据的默认 30 次优化残差约 0.87 px，充分收敛后约 0.077 px。
验证实际求解结果，防止退回未收敛但能通过单目 RMS 门槛的状态。
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib


def test_off_axis_views_converge_without_dropping_samples(tmp_path, monkeypatch):
    path = Path(__file__).parent / 'data/camera0_convergence.npz'
    if not path.is_file():
        pytest.skip('此回归用例需要原始圆心数据')
    with np.load(path) as fixture:
        points = fixture['image_points']
    monkeypatch.setattr(calib, 'calibration_settings', {
        'frame_width': 1280, 'frame_height': 720,
        'circle_grid_layout': 'symmetric', 'circle_grid_columns': 7, 'circle_grid_rows': 6,
        'circle_grid_column_spacing_cm': 1, 'circle_grid_row_spacing_cm': 1,
    })
    for index in range(len(points)):
        (tmp_path / f'camera0_{index}.png').touch()
    monkeypatch.setattr(calib, 'read_board_view', lambda filename, *_:
                        (None, points[int(Path(filename).stem.rsplit('_', 1)[1])]))
    matrix, distortion, stats = calib.calibrate_camera_for_intrinsic_parameters(
        str(tmp_path / 'camera0_*.png'), review=False)
    assert stats['accepted_images'] == 33
    assert stats['rms_px'] < 0.10
    assert 870 < matrix[0, 0] < 930
    assert 870 < matrix[1, 1] < 930
    # 继续迭代也不应发生明显漂移；残差下降不能只靠到达新的迭代上限。
    _, obj, _ = calib.calibration_pattern()
    rms, refined, _, _, _ = cv.calibrateCamera(
        [obj] * len(points), list(points), (1280, 720), matrix.copy(), distortion.copy(),
        flags=cv.CALIB_USE_INTRINSIC_GUESS,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 400, 1e-12))
    assert abs(rms - stats['rms_px']) < 1e-6
    np.testing.assert_allclose(refined, matrix, atol=0.02)
