"""用已知针孔场景验证米制尺度、基线方向、缩放和 PLY 颜色。"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('max_width', [96, 48])
def test_known_plane_in_meters(axis, sign, max_width):
    width, height = 96, 55
    focal, baseline_cm, z_cm = 120., 8., 160.
    cx, cy = 47.5, 27.
    k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    translation = np.zeros(3)
    translation[axis] = -sign * baseline_cm
    _, _, _, _, q, _, _ = cv.stereoRectify(
        k, np.zeros(5), k, np.zeros(5), (width, height), np.eye(3), translation,
        flags=cv.CALIB_ZERO_DISPARITY,
    )
    images = [np.zeros((height, width, 3), np.uint8) for _ in range(2)]
    masks = [np.ones((height, width), bool) for _ in range(2)]
    images, masks, q = depth.resize_for_matching(images, masks, q, axis, max_width)
    new_height, new_width = images[0].shape[:2]
    scale_x, scale_y = new_width / width, new_height / height
    disparity = np.full((new_height, new_width),
                        sign * focal * baseline_cm / z_cm * (scale_x, scale_y)[axis], np.float32)
    valid = np.ones(disparity.shape, bool)
    valid[0, 0] = False
    points = depth.disparity_to_points(disparity, valid, q)
    row, col = np.indices(disparity.shape)
    u, v = (col + .5) / scale_x - .5, (row + .5) / scale_y - .5
    expected = np.stack(((u - cx) * z_cm / focal / 100,
                         (v - cy) * z_cm / focal / 100,
                         np.full_like(u, z_cm / 100)), axis=2)
    np.testing.assert_allclose(points[valid], expected[valid], atol=1e-6)
    assert np.isnan(points[0, 0]).all()


def test_ply_units_colors_and_filter(tmp_path):
    points = np.array([[[.1, -.2, 1.5], [0, 0, 9], [np.nan] * 3]], np.float32)
    image = np.array([[[11, 22, 33], [1, 2, 3], [0, 0, 0]]], np.uint8)
    valid = np.array([[True, True, False]])
    count = depth.save_point_cloud(tmp_path, points, image, valid, max_depth=5)
    assert count == 1
    content = (tmp_path / 'point_cloud.ply').read_bytes()
    header, binary = content.split(b'end_header\n', 1)
    assert b'element vertex 1' in header and b'units meter' in header
    import struct
    x, y, z, r, g, b = struct.unpack('<fffBBB', binary)
    np.testing.assert_allclose([x, y, z], [.1, -.2, 1.5])
    assert (r, g, b) == (33, 22, 11)
    np.testing.assert_array_equal(np.load(tmp_path / 'points_m.npy'), points)


def test_invalid_and_behind_camera_points():
    # 标准 Q：f = 100 px，基线 10 cm，Z = f * baseline / disparity。
    q = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 100], [0, 0, .1, 0]], float)
    disparity = np.array([[10, -10, 0, np.nan]], np.float32)
    valid = np.ones(disparity.shape, bool)
    points = depth.disparity_to_points(disparity, valid, q)
    np.testing.assert_array_equal(valid, [[True, False, False, False]])
    assert points[0, 0, 2] == pytest.approx(1)
    assert np.isnan(points[~valid]).all()


def test_preview_click_reads_displayed_pixel_and_refreshes(monkeypatch, capsys):
    view = depth.LiveDepthView('test')
    panels = np.zeros((360, 1280, 3), np.uint8)
    points = np.empty((360, 640, 3), np.float32)
    points[:] = (0., 3., 4.)
    points[6, 9] = np.nan
    displays, labels = [], []
    monkeypatch.setattr(cv, 'imshow', lambda _, canvas: displays.append(canvas))
    put_text = cv.putText

    def track_text(canvas, label, *args):
        labels.append(label)
        return put_text(canvas, label, *args)

    monkeypatch.setattr(cv, 'putText', track_text)
    view.show(panels, points, 'status')
    view.measure(cv.EVENT_LBUTTONDOWN, 8, 5, 0, None)
    left_readout = labels[-2]
    assert '4.000 m' in left_readout and '5.000 m' in left_readout
    assert np.all(displays[-1][5, [8, 648]] == 255)
    view.measure(cv.EVENT_LBUTTONDOWN, 649, 6, 0, None)
    assert 'No valid depth at (9, 6)' == labels[-2]
    view.measure(cv.EVENT_LBUTTONDOWN, 648, 5, 0, None)
    assert labels[-2] == left_readout
    before = len(displays)
    view.measure(cv.EVENT_LBUTTONDOWN, 8, 360, 0, None)
    assert len(displays) == before

    moved = points.copy()
    moved[5, 8] = np.nan
    view.show(panels, moved, 'next frame')
    assert 'No valid depth at (8, 5)' == labels[-2]
    output = capsys.readouterr().out
    assert output.count('前向深度 Z=4.0000 m，直线距离 r=5.0000 m') == 2
    assert '像素 (9, 6) 无有效深度' in output


@pytest.mark.parametrize('rectification', ['pinhole', 'erp'])
@pytest.mark.parametrize('save_width', [0, 960])
def test_live_snapshot_with_recorded_pair(tmp_path, monkeypatch, rectification, save_width):
    """相机替换为已知图对，验证实时 S 保存分支；不代表硬件同步验收。"""
    from types import SimpleNamespace
    import json
    import calib

    project = Path(__file__).resolve().parents[1]
    run = project / 'calibration_runs/run_qv_duiw4'
    if not (run / 'frames_pair/camera0_0.png').is_file():
        pytest.skip('此回归用例需要原始双目照片和参数')
    frames = [cv.imread(str(run / 'frames_pair' / f'camera{i}_0.png')) for i in range(2)]

    class Replay:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return [frame.copy() for frame in frames], 4.5

    monkeypatch.setattr(calib, 'open_stereo_capture', Replay)
    for name in ('namedWindow', 'resizeWindow', 'setMouseCallback', 'imshow', 'destroyAllWindows'):
        monkeypatch.setattr(cv, name, lambda *args: None)
    keys = iter([ord('s'), ord('q')])
    monkeypatch.setattr(cv, 'waitKey', lambda _: next(keys))
    monkeypatch.setattr(cv, 'getWindowProperty', lambda *_: 1)
    remap_calls = []
    remap = cv.remap

    def track_remap(image, map_x, map_y, *args, **kwargs):
        remap_calls.append((id(map_x), id(map_y)))
        return remap(image, map_x, map_y, *args, **kwargs)

    monkeypatch.setattr(cv, 'remap', track_remap)
    matching_widths = []
    original_compute = depth.compute_disparity

    def track_matching(reference, other, *args, **kwargs):
        matching_widths.append(reference.shape[1])
        return original_compute(reference, other, *args, **kwargs)

    monkeypatch.setattr(depth, 'compute_disparity', track_matching)
    args = SimpleNamespace(config=project / 'calibration_settings.yaml',
                           parameters=run / 'camera_parameters', live=True,
                           dense_preview=True, num_disparities=80, min_disparity=-80,
                           match_width=480, save_width=save_width,
                           point_cloud=True, cloud_max_depth=None, output=tmp_path,
                           matcher='sgbm', pair=0, pairs_dir=run / 'frames_pair', rectification=rectification)
    depth.live_preview(args, (1280, 720), None)
    assert len(remap_calls) == 4
    assert remap_calls[:2] == remap_calls[2:]  # 两帧实际复用同一组左右映射表。
    saved, = tmp_path.glob('capture_*')
    xyz = np.load(saved / 'points_m.npy')
    z = np.load(saved / 'depth_m.npy')
    valid = np.load(saved / 'valid_mask.npy')
    np.testing.assert_array_equal(xyz[:, :, 2], z)
    np.testing.assert_array_equal(np.isfinite(z), valid)
    assert valid.mean() > .5
    assert z.shape == ((540, 960) if save_width else (270, 480))
    assert matching_widths == ([480, 480, 960, 960, 480, 480] if save_width else [480] * 4)
    if rectification == 'pinhole' and not save_width:
        assert .80 < valid.mean() < .83
    for i, original in enumerate(frames):
        np.testing.assert_array_equal(cv.imread(str(saved / f'camera{i}_0.png')), original)
    metadata = json.loads((saved / 'metadata.json').read_text())
    assert metadata['ply_point_count'] == int(valid.sum())
    assert metadata['driver_delta_ms'] == 4.5
    assert metadata['units'] == 'meter'
    assert metadata['rectification'] == rectification
    assert metadata['matching_size'] == list(z.shape[::-1])
    assert metadata['preview_matching_size'] == [480, 270]
    assert ('Q_cm' in metadata) == (rectification == 'pinhole')
    assert ('erp_grid' in metadata) == (rectification == 'erp')
    np.testing.assert_allclose(np.load(saved / 'range_m.npy'), np.linalg.norm(xyz, axis=2))
