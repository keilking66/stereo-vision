"""列出 USB 相机、绑定稳定路径，并验证双路实际采集。"""

import argparse
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import numpy as np
import yaml


def stable_device(device):
    node = Path(f'/dev/video{device}' if str(device).isdigit() else device)
    if not node.exists():
        raise ValueError(f'设备不存在：{node}。请先接好两台 USB 相机，再运行 ./run.sh devices。')
    for alias in sorted(Path('/dev/v4l/by-path').glob('*index0')):
        if alias.resolve() == node.resolve():
            return str(alias)
    return str(node)


def list_devices():
    nodes = sorted(Path('/sys/class/video4linux').glob('video*'))
    if not nodes:
        print('未发现 V4L2 相机。')
    for node in nodes:
        device = Path('/dev') / node.name
        print(f'{device}: {(node / "name").read_text().strip()} '
              f'[{"可见" if device.exists() else "设备未映射到当前环境"}]')
    for alias in sorted(Path('/dev/v4l/by-path').glob('*index0')):
        print(f'{alias} -> {alias.resolve()}')
    print('同一 USB 摄像头可能暴露图像、红外和元数据节点，不能按节点数量当作两台相机。')
    if shutil.which('v4l2-ctl'):
        for alias in sorted(Path('/dev/v4l/by-path').glob('*index0')):
            print(f'\n{alias} 的格式和控制项：', flush=True)
            subprocess.run(['v4l2-ctl', '-d', str(alias), '--list-formats-ext', '--list-ctrls'], check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('calibration_settings.local.yaml'))
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--configure', nargs=2, metavar=('CAMERA0', 'CAMERA1'))
    parser.add_argument('--capture-pairs', type=int, default=0)
    args = parser.parse_args()
    if args.capture_pairs < 0:
        parser.error('--capture-pairs 不能为负数。')
    if args.list:
        list_devices()
        return
    settings = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.configure:
        devices = [stable_device(device) for device in args.configure]
        if Path(devices[0]).resolve() == Path(devices[1]).resolve():
            raise ValueError('camera0 和 camera1 不能使用同一个设备。')
        settings.update(dict(zip(('camera0', 'camera1'), devices)))
        args.config.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding='utf-8')
        print(f'已写入 {args.config}。请遮挡镜头确认编号，核对 capture_controls 后运行 ./run.sh check。')
        return
    devices = [stable_device(settings[name]) for name in ('camera0', 'camera1')]
    if Path(devices[0]).resolve() == Path(devices[1]).resolve():
        raise ValueError('两路配置指向同一设备。')
    for name, device in zip(('camera0', 'camera1'), devices):
        print(f'{name}: {device}')
    if args.capture_pairs:
        import calib
        calib.parse_calibration_settings_file(args.config)
        calib.calibration_pattern()
        deltas = []
        size = (settings['frame_width'], settings['frame_height'])
        with calib.open_stereo_capture() as cameras:
            start = monotonic()
            for _ in range(args.capture_pairs):
                frames, delta = cameras.read()
                if any(frame.shape[:2][::-1] != size for frame in frames):
                    raise RuntimeError('实际图像分辨率与配置不一致。')
                deltas.append(delta)
            elapsed = monotonic() - start
        print(f'采集 {len(deltas)} 对，{len(deltas) / elapsed:.1f} 对/秒，'
              f'时间差中位数 {np.median(deltas):.2f} ms，最大 {max(deltas):.2f} ms。')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(str(error))
