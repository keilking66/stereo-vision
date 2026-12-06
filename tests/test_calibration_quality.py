import copy
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration_quality import activate_calibration, calibration_quality


def saved_report(run):
    path = ROOT / 'calibration_runs' / run / 'camera_parameters' / 'stereo_calibration.yaml'
    if not path.is_file():
        pytest.skip('此回归用例需要原始标定报告')
    return yaml.safe_load(path.read_text())


def test_failed_field_calibration_does_not_replace_active_marker(tmp_path):
    report = saved_report('run_4u02jc0h')
    marker = tmp_path / 'active_calibration.txt'
    marker.write_text('previous-calibration\n')
    with pytest.raises(ValueError, match='未通过'):
        activate_calibration(report, tmp_path / 'bad', marker)
    assert marker.read_text() == 'previous-calibration\n'
    marker.unlink()
    with pytest.raises(ValueError):
        activate_calibration(report, tmp_path / 'bad', marker)
    assert not marker.exists()


def test_known_good_report_can_activate(tmp_path):
    marker = tmp_path / 'active_calibration.txt'
    activate_calibration(saved_report('run_al3dd6xs'), tmp_path / 'good', marker)
    assert marker.read_text().strip() == str(tmp_path / 'good')


@pytest.mark.parametrize('invalid', [None, float('nan'), float('inf'), -1, '0.1'])
def test_missing_or_invalid_error_cannot_pass(invalid):
    report = copy.deepcopy(saved_report('run_al3dd6xs'))
    report['stereo']['rms_px'] = invalid
    assert not calibration_quality(report)['passed']


def test_no_common_points_cannot_pass():
    report = copy.deepcopy(saved_report('run_al3dd6xs'))
    report['stereo']['rectified_common_point_count'] = 0
    assert not calibration_quality(report)['passed']
