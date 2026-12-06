"""本机实时入口的基本质量门槛；不能替代独立图对和实测距离验收。"""

import math
from pathlib import Path


def calibration_quality(report):
    # 项目的工程门槛，不是 OpenCV 通用精度标准。
    limits = {'mono_rms_px': 1.0, 'stereo_rms_px': 1.0,
              'alignment_median_px': 1.0, 'alignment_p95_px': 3.0}
    reasons = []
    if not isinstance(report, dict):
        return {'passed': False, 'limits': limits, 'reasons': ['标定报告格式无效']}

    def number(section, key):
        data = report.get(section)
        value = data.get(key) if isinstance(data, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            reasons.append(f'{section}.{key} 缺失或非有限数值')
            return None
        return value

    for section, key, limit in (
        ('camera0', 'rms_px', limits['mono_rms_px']),
        ('camera1', 'rms_px', limits['mono_rms_px']),
        ('stereo', 'rms_px', limits['stereo_rms_px']),
        ('stereo', 'rectified_alignment_median_px', limits['alignment_median_px']),
        ('stereo', 'rectified_alignment_p95_px', limits['alignment_p95_px']),
    ):
        value = number(section, key)
        if value is not None and not 0 <= value <= limit:
            reasons.append(f'{section}.{key}={value:.3f} px，不在 0～{limit:g} px 内')
    for key in ('accepted_pairs', 'baseline_cm', 'total_point_count', 'rectified_common_point_count'):
        value = number('stereo', key)
        if value is not None and value <= 0:
            reasons.append(f'stereo.{key} 必须大于 0，当前为 {value:g}')
    return {'passed': not reasons, 'limits': limits, 'reasons': reasons}


def activate_calibration(report, output_dir, marker='active_calibration.txt'):
    quality = calibration_quality(report)
    if not quality['passed']:
        raise ValueError('标定未通过基本质量检查，未激活：' + '；'.join(quality['reasons']))
    Path(marker).write_text(str(Path(output_dir).resolve()) + '\n', encoding='utf-8')
